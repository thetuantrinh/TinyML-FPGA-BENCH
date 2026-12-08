-- CMSIS-NN compatible int8 elementwise add (arm_elementwise_add_s8). Golden: golden/tfb/cmsis.py elementwise_add_s8.
--   in : one beat = one element pair, lane 0 (bits 7..0) = a, lane 1 (bits 15..8) = b
--   out: one int8 per input beat
--   ia = requant((a + A_OFF) << LEFT_SHIFT, A_MULT, A_SHIFT)
--   ib = requant((b + B_OFF) << LEFT_SHIFT, B_MULT, B_SHIFT)
--   y  = clamp(requant(ia + ib, OUT_MULT, OUT_SHIFT) + OUT_OFF, ACT_MIN, ACT_MAX)
--   requant(v, m, s) = div_pow2(dhm_nosat(v << max(s, 0), m), max(-s, 0)) (CMSIS-NN arm_nn_requantize, 32-bit wrap)
-- One requantisation unit (one 32x32 multiplier) is shared by the three requantisations:
--   cycle RA (accepts the beat, requantises a), RB (b, sum), RO (output requant, clamp, write output register).
-- Throughput: 3 cycles per element (in_ready is high one cycle in three), latency 3 cycles.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.tfb_pkg.all;

entity tfb_add is
    generic (
        A_OFF, A_MULT, A_SHIFT       : integer := 0;
        B_OFF, B_MULT, B_SHIFT       : integer := 0;
        LEFT_SHIFT                   : natural := 0;
        OUT_OFF, OUT_MULT, OUT_SHIFT : integer := 0;
        ACT_MIN                      : integer := -128;
        ACT_MAX                      : integer := 127);
    port (
        clk, rst  : in  std_logic;
        in_valid  : in  std_logic;
        in_ready  : out std_logic;
        in_data   : in  std_logic_vector(15 downto 0);
        out_valid : out std_logic;
        out_ready : in  std_logic;
        out_data  : out std_logic_vector(7 downto 0));
end entity;

architecture rtl of tfb_add is
    type state_t is (RA, RB, RO);
    signal state : state_t := RA;
    signal b_r   : signed(7 downto 0);
    signal ia    : signed(31 downto 0);
    signal sum   : signed(31 downto 0);
    signal ov    : std_logic := '0';
    -- shared requantisation unit
    signal rq_v, rq_m, rq_y : signed(31 downto 0);
    signal rq_ls, rq_rs     : natural range 0 to 31;

    function lsh(s : integer) return natural is
    begin
        if s > 0 then return s; else return 0; end if;
    end function;
    function rsh(s : integer) return natural is
    begin
        if s < 0 then return -s; else return 0; end if;
    end function;
    -- (x + off) << LEFT_SHIFT, wrapped to 32 bits
    function pre(x : signed(7 downto 0); off : integer) return signed is
    begin
        return shift_left(resize(x, 32) + off, LEFT_SHIFT);
    end function;
begin
    in_ready  <= '1' when state = RA else '0';
    out_valid <= ov;

    -- operand multiplexer of the shared unit
    process (all)
    begin
        case state is
            when RA =>
                rq_v <= pre(signed(in_data(7 downto 0)), A_OFF); rq_m <= to_signed(A_MULT, 32);
                rq_ls <= lsh(A_SHIFT); rq_rs <= rsh(A_SHIFT);
            when RB =>
                rq_v <= pre(b_r, B_OFF); rq_m <= to_signed(B_MULT, 32);
                rq_ls <= lsh(B_SHIFT); rq_rs <= rsh(B_SHIFT);
            when RO =>
                rq_v <= sum; rq_m <= to_signed(OUT_MULT, 32);
                rq_ls <= lsh(OUT_SHIFT); rq_rs <= rsh(OUT_SHIFT);
        end case;
    end process;
    rq_y <= div_pow2(dhm_nosat(shift_left(rq_v, rq_ls), rq_m), rq_rs);

    process (clk)
        variable y : signed(32 downto 0);
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state <= RA; ov <= '0';
            else
                if out_ready = '1' then
                    ov <= '0';
                end if;
                case state is
                    when RA =>
                        if in_valid = '1' then
                            ia <= rq_y; b_r <= signed(in_data(15 downto 8)); state <= RB;
                        end if;
                    when RB =>
                        sum <= ia + rq_y; state <= RO;        -- 32-bit wrap, as CMSIS-NN
                    when RO =>
                        if ov = '0' or out_ready = '1' then
                            y := resize(rq_y, 33) + OUT_OFF;
                            if y < ACT_MIN then
                                y := to_signed(ACT_MIN, 33);
                            elsif y > ACT_MAX then
                                y := to_signed(ACT_MAX, 33);
                            end if;
                            out_data <= std_logic_vector(y(7 downto 0));
                            ov <= '1'; state <= RA;
                        end if;
                end case;
            end if;
        end if;
    end process;
end architecture;
