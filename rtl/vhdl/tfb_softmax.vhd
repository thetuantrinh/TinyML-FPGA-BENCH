-- CMSIS-NN compatible int8 softmax (arm_softmax_s8), sequential low-area datapath.
-- Golden: golden/tfb/cmsis.py softmax_s8 (exp_on_negative_values, one_over_one_plus_x).
--   in : rows of ROW int8 values, one per beat
--   out: ROW int8 values per row, same order
--   MULT = input_beta_multiplier, SHIFT = input_beta_left_shift (>= 0), DIFF_MIN (<= 0), as produced by TFLite.
-- Per row:
--   LOAD   ROW beats into an inferred RAM, running max                            (pass 1)
--   SUM    sum = wrap32(sum_k div_pow2(exp(srdhm(diff_k << SHIFT, MULT)), 12)) over diff_k >= DIFF_MIN (pass 2)
--   RECIP  headroom = clz(sum), scale = one_over_one_plus_x((sum << headroom) - 2^31), bits = 35 - headroom
--   OUT    y_k = clamp(div_pow2(srdhm(scale, exp_k), bits) - 128), -128 if diff_k < DIFF_MIN or bits > 31 (pass 3)
-- All products go through ONE shared 32x32 saturating rounding doubling high multiply (srdhm) unit; exp and
-- 1/(1+x) are evaluated as micro-sequences on it. exp is recomputed in pass 3 instead of being stored: this keeps
-- the only memory at ROW bytes (storing the exps would need a second ROW x 32-bit RAM, 4x the input buffer) at the
-- cost of 14 cycles per element.
-- Cycles per row (no stalls, n_ok = elements with diff >= DIFF_MIN):
--   ROW (load) + 1 (prefetch) + 14*n_ok + (ROW - n_ok) (sum) + 9 (recip) + 16*n_ok + 2*(ROW - n_ok) (out + handshake)
--   = 31*ROW + 10 when every element is in range (bits > 31: the out pass is 2*ROW).
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.tfb_pkg.all;

entity tfb_softmax is
    generic (
        ROW      : positive := 1;
        MULT     : integer  := 1073741824;
        SHIFT    : natural  := 0;
        DIFF_MIN : integer  := -128);
    port (
        clk, rst  : in  std_logic;
        in_valid  : in  std_logic;
        in_ready  : out std_logic;
        in_data   : in  std_logic_vector(7 downto 0);
        out_valid : out std_logic;
        out_ready : in  std_logic;
        out_data  : out std_logic_vector(7 downto 0));
end entity;

architecture rtl of tfb_softmax is
    subtype s32 is signed(31 downto 0);
    constant Q31_MAX : s32 := x"7FFFFFFF";
    constant Q31_MIN : s32 := x"80000000";
    type c7_t is array (0 to 6) of s32;
    constant EXP_C : c7_t := (to_signed(1672461947, 32), to_signed(1302514674, 32), to_signed(790015084, 32),
                              to_signed(290630308, 32), to_signed(39332535, 32), to_signed(720401, 32),
                              to_signed(242, 32));

    -- saturating left shift by a constant e (gemmlowp SaturatingRoundingMultiplyByPOT, e > 0)
    function mul_pow2(v : s32; e : natural) return s32 is
        constant thr : integer := 2 ** (31 - e) - 1;
    begin
        if v > thr then
            return Q31_MAX;
        elsif v < -thr then
            return Q31_MIN;
        else
            return shift_left(v, e);
        end if;
    end function;

    function clz32(v : s32) return natural is
    begin
        for k in 31 downto 0 loop
            if v(k) = '1' then
                return 31 - k;
            end if;
        end loop;
        return 32;
    end function;

    -- rounding shift right by a variable amount 0..31, midpoint away from zero (div_pow2)
    function div_pow2_v(x : s32; e : natural range 0 to 31) return s32 is
        variable mask, rem_v, thr, res : s32;
    begin
        mask  := shift_left(to_signed(1, 32), e) - 1;
        rem_v := x and mask;
        res   := shift_right(x, e);
        thr   := shift_right(mask, 1);
        if res(31) = '1' then
            thr := thr + 1;
        end if;
        if rem_v > thr then
            res := res + 1;
        end if;
        return res;
    end function;

    type ram_t is array (0 to ROW - 1) of signed(7 downto 0);
    signal xram : ram_t;
    signal ra   : natural range 0 to ROW - 1;
    signal x_r  : signed(7 downto 0);

    type state_t is (S_LOAD, S_PRE, S_SUM, S_RECIP, S_OUT, S_EMIT);
    signal state : state_t := S_LOAD;
    signal ld    : natural range 0 to ROW - 1 := 0;
    signal idx   : natural range 0 to ROW - 1 := 0;
    signal st    : natural range 0 to 14 := 0;        -- exp / recip micro-step
    signal lastf : std_logic := '0';
    signal mx    : signed(7 downto 0) := (others => '0');

    -- datapath registers
    signal val, x, x2, t, res, y : s32 := (others => '0');
    signal remb  : std_logic_vector(6 downto 0) := (others => '0');
    signal vz    : std_logic := '0';
    signal sum, half, xo, b, scale : s32 := (others => '0');
    signal bits  : natural range 0 to 31 := 0;
    signal outz  : std_logic := '0';
    signal ov    : std_logic := '0';

    -- shared multiplier, pipelined: the 64-bit product is registered (phase 0) and rounded in phase 1; every
    -- micro-step of S_SUM / S_OUT / S_RECIP therefore takes two cycles (ph = 0, 1)
    signal ma, mb, mp : s32;
    signal prod_r     : signed(63 downto 0) := (others => '0');
    signal sat_r, neg_r, ph : std_logic := '0';
    -- combinational helpers
    signal diff  : signed(31 downto 0);
    signal ok    : std_logic;
    signal x_c   : s32;
    signal rem_c : s32;
    signal e_c   : s32;
    signal adv   : std_logic;
begin
    diff  <= resize(x_r, 32) - resize(mx, 32);
    ok    <= '1' when to_integer(diff) >= DIFF_MIN else '0';
    -- x = (val mod 2^24 - 2^24) << 5 + 2^28 ; remainder = (val mod 2^24 - 2^24) - val
    process (all)
        variable vmq : s32;
    begin
        vmq   := signed(x"00" & std_logic_vector(val(23 downto 0))) - to_signed(2 ** 24, 32);
        x_c   <= shift_left(vmq, 5) + to_signed(2 ** 28, 32);
        rem_c <= vmq - val;
    end process;
    e_c <= Q31_MAX when vz = '1' else res;

    -- operand select of the shared srdhm unit
    process (all)
    begin
        ma <= x2; mb <= x2;
        case state is
            when S_RECIP =>
                case st is
                    when 1          => ma <= half; mb <= to_signed(-1010580540, 32);
                    when 2 | 4 | 6  => ma <= half; mb <= xo;
                    when others     => ma <= xo;   mb <= b;
                end case;
            when others =>
                case st is
                    when 0      => ma <= shift_left(diff, SHIFT); mb <= to_signed(MULT, 32);
                    when 1      => ma <= x_c; mb <= x_c;
                    when 2      => ma <= x2;  mb <= x2;
                    when 3      => ma <= x2;  mb <= x;
                    when 4      => ma <= t;   mb <= to_signed(715827883, 32);
                    when 5      => ma <= to_signed(1895147668, 32); mb <= x + t;
                    when 6 to 12 => ma <= res; mb <= EXP_C(st - 6);
                    when others => ma <= scale; mb <= e_c;
                end case;
        end case;
    end process;
    process (clk)
    begin
        if rising_edge(clk) then
            prod_r <= ma * mb;
            if ma = Q31_MIN and mb = Q31_MIN then sat_r <= '1'; else sat_r <= '0'; end if;
            neg_r <= ma(31) xor mb(31);
        end if;
    end process;
    process (all)                                       -- second half of srdhm (tfb_pkg), same result
        variable p, q : signed(63 downto 0);
    begin
        if neg_r = '1' then p := prod_r + (1 - 2 ** 30); else p := prod_r + 2 ** 30; end if;
        if p(63) = '0' then q := shift_right(p, 31); else q := -shift_right(-p, 31); end if;
        if sat_r = '1' then mp <= Q31_MAX; else mp <= q(31 downto 0); end if;
    end process;

    -- input buffer: inferred RAM, one write port (LOAD), one registered read with combinational address.
    -- The read address runs one element ahead at micro-step 0, so x_r always holds element idx at step 0.
    adv <= '1' when (state = S_SUM or state = S_OUT) and st = 0 and ph = '1' else '0';
    ra  <= 0 when adv = '1' and idx = ROW - 1 else idx + 1 when adv = '1' else idx;
    process (clk)
    begin
        if rising_edge(clk) then
            if state = S_LOAD and in_valid = '1' then
                xram(ld) <= signed(in_data);
            end if;
            x_r <= xram(ra);
        end if;
    end process;

    in_ready  <= '1' when state = S_LOAD else '0';
    out_valid <= ov;

    process (clk)
        variable sv, tv : signed(33 downto 0);
        variable hd     : natural range 0 to 32;
        variable vv     : s32;
        variable o      : s32;
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state <= S_LOAD; ld <= 0; idx <= 0; st <= 0; ov <= '0'; sum <= (others => '0');
                lastf <= '0'; outz <= '0'; ph <= '0';
            else
                if state = S_SUM or state = S_OUT or state = S_RECIP then ph <= not ph; else ph <= '0'; end if;
                case state is
                    when S_LOAD =>
                        if in_valid = '1' then
                            if ld = 0 or signed(in_data) > mx then
                                mx <= signed(in_data);
                            end if;
                            if ld = ROW - 1 then
                                ld <= 0; state <= S_PRE;
                            else
                                ld <= ld + 1;
                            end if;
                        end if;

                    when S_PRE =>                                    -- x_r <= xram(0)
                        idx <= 0; st <= 0; sum <= (others => '0'); state <= S_SUM;

                    when S_SUM | S_OUT =>
                        if ph = '1' then
                        case st is
                            when 0 =>
                                if idx = ROW - 1 then
                                    idx <= 0; lastf <= '1';
                                else
                                    idx <= idx + 1; lastf <= '0';
                                end if;
                                val <= mp;
                                if ok = '0' or (state = S_OUT and outz = '1') then
                                    if state = S_SUM then
                                        if idx = ROW - 1 then
                                            st <= 0; state <= S_RECIP;
                                        end if;
                                    else
                                        out_data <= x"80"; ov <= '1'; state <= S_EMIT;
                                    end if;
                                else
                                    st <= 1;
                                end if;
                            when 1 =>
                                x <= x_c; x2 <= mp; remb <= std_logic_vector(rem_c(30 downto 24));
                                if val = 0 then vz <= '1'; else vz <= '0'; end if;
                                st <= 2;
                            when 2 =>
                                t <= mp; st <= 3;
                            when 3 =>
                                t <= div_pow2_v(t, 2) + mp; st <= 4;
                            when 4 =>
                                t <= div_pow2_v(mp + x2, 1); st <= 5;
                            when 5 =>
                                res <= to_signed(1895147668, 32) + mp; st <= 6;
                            when 6 to 12 =>
                                if remb(st - 6) = '1' then
                                    res <= mp;
                                end if;
                                st <= st + 1;
                            when 13 =>
                                if state = S_SUM then
                                    sum <= sum + div_pow2_v(e_c, 12);
                                    st <= 0;
                                    if lastf = '1' then
                                        state <= S_RECIP;
                                    end if;
                                else
                                    y <= mp; st <= 14;
                                end if;
                            when 14 =>
                                o := div_pow2_v(y, bits) - 128;
                                if o > 127 then
                                    out_data <= x"7F";
                                elsif o < -128 then
                                    out_data <= x"80";
                                else
                                    out_data <= std_logic_vector(o(7 downto 0));
                                end if;
                                ov <= '1'; st <= 0; state <= S_EMIT;
                        end case;
                        end if;

                    when S_RECIP =>
                        if ph = '1' then
                        case st is
                            when 0 =>
                                hd := clz32(sum);
                                if sum > 0 then
                                    vv := shift_left(sum, hd) - Q31_MIN;     -- wraps like int32
                                else
                                    vv := Q31_MIN;
                                end if;
                                -- half_denominator = (int32)((v + Q31_MAX +/- 1) / 2), C division truncating
                                sv := resize(vv, 34) + resize(Q31_MAX, 34);
                                if sv(33) = '0' then
                                    tv := sv + 1;
                                    tv := shift_right(tv, 1);
                                else
                                    tv := 1 - sv;
                                    tv := -shift_right(tv, 1);
                                end if;
                                half <= tv(31 downto 0);
                                if hd < 4 then
                                    outz <= '1'; bits <= 31;
                                else
                                    outz <= '0'; bits <= 35 - hd;
                                end if;
                                st <= 1;
                            when 1 =>
                                xo <= to_signed(1515870810, 32) + mp; st <= 2;
                            when 2 | 4 | 6 =>
                                b <= to_signed(2 ** 29, 32) - mp; st <= st + 1;
                            when 3 | 5 | 7 =>
                                xo <= xo + mul_pow2(mp, 2); st <= st + 1;
                            when others =>
                                scale <= mul_pow2(xo, 1); st <= 0; state <= S_OUT;
                        end case;
                        end if;

                    when S_EMIT =>
                        if out_ready = '1' then
                            ov <= '0';
                            if lastf = '1' then
                                state <= S_LOAD;
                            else
                                state <= S_OUT;
                            end if;
                        end if;
                end case;
            end if;
        end if;
    end process;
end architecture;
