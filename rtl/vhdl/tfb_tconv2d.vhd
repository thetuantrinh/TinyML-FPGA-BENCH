-- CMSIS-NN compatible int8 transpose convolution, one MAC per cycle (gather formulation).
-- Golden: golden/tfb/cmsis.py transpose_conv_s8 (arm_transpose_conv_s8), whose scatter form is
--   out[iy*SY - PY + ky][ix*SX - PX + kx][oc] += (x[iy][ix][ic] + IN_OFF) * w[oc][ky][kx][ic].
-- This engine computes every output in NHWC order by gathering:
--   acc = bias[oc] + sum_{ky,kx,ic} (x[iy][ix][ic] + IN_OFF) * w[oc][ky][kx][ic]
--   with iy = (oy + PY - ky) / SY an exact integer in [0, H) (same for ix), other taps contribute nothing;
--   y   = clamp(cmsis_requant(acc, mult[oc], shift[oc]) + OUT_OFF, ACT_MIN, ACT_MAX)
-- No divider: the quotient/remainder of (oy + PY) / SY and (ox + PX) / SX are tracked by incremental counters,
-- and only the taps of the right phase (ky = ry, ry + SY, ...; kx = rx, rx + SX, ...) are visited, with
-- iy (ix) decremented by one per step. An output with no tap of the right phase (K < S) costs one idle tap.
--   in : H*W*CI int8 values (NHWC order, one per beat) form one frame
--   out: OH*OW*CO int8 values (NHWC order, one per beat); OH, OW are free (natural size (H-1)*SY + KH - 2*PY)
-- ROM files (hex, one two's-complement word per line): W_FILE CO*KH*KW*CI bytes in [oc][ky][kx][ic] order,
-- B_FILE CO int32 biases, M_FILE CO int32 multipliers, S_FILE CO shifts (int32, -31..30).
-- Cycles per frame: H*W*CI load beats + sum over outputs of (T(oy,ox) + 3) + OH*OW (phase setup) + output
-- handshake stalls, where T = max(1, NY(oy)*NX(ox)*CI), NY(oy) = #{ky < KH : ky = (oy+PY) mod SY (mod SY)}
-- (about KH/SY) and NX likewise; i.e. about OH*OW*(CO*(KH*KW*CI/(SY*SX) + 3) + 1).
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.tfb_pkg.all;

entity tfb_tconv2d is
    generic (
        H, W, CI, CO       : positive := 1;
        KH, KW             : positive := 1;
        SY, SX             : positive := 1;
        PY, PX             : natural  := 0;
        OH, OW             : positive := 1;
        IN_OFF             : integer  := 0;
        OUT_OFF            : integer  := 0;
        ACT_MIN            : integer  := -128;
        ACT_MAX            : integer  := 127;
        W_FILE             : string   := "weights.mem";
        B_FILE             : string   := "bias.mem";
        M_FILE             : string   := "mult.mem";
        S_FILE             : string   := "shift.mem";
        W_INIT, B_INIT, M_INIT, S_INIT : integer_vector := NO_INIT);  -- optional ROM data (see tfb_pkg.rom_vals)
    port (
        clk, rst  : in  std_logic;
        in_valid  : in  std_logic;
        in_ready  : out std_logic;
        in_data   : in  std_logic_vector(7 downto 0);
        out_valid : out std_logic;
        out_ready : in  std_logic;
        out_data  : out std_logic_vector(7 downto 0));
end entity;

architecture rtl of tfb_tconv2d is
    constant NX   : positive := H * W * CI;
    constant NT   : positive := KH * KW * CI;         -- taps per output channel in the ROM
    constant NWT  : positive := CO * NT;
    -- phase of the first output row / column: (PY) = QY0*SY + RY0 (elaboration-time constants)
    constant QY0  : natural := PY / SY;
    constant RY0  : natural := PY mod SY;
    constant QX0  : natural := PX / SX;
    constant RX0  : natural := PX mod SX;
    constant QYM  : natural := (OH + PY) / SY + 1;    -- bounds of the quotient counters
    constant QXM  : natural := (OW + PX) / SX + 1;

    type wrom_t is array (0 to NWT - 1) of signed(7 downto 0);
    type i32rom_t is array (0 to CO - 1) of signed(31 downto 0);
    type xram_t is array (0 to NX - 1) of signed(7 downto 0);

    impure function init_w return wrom_t is
        constant v : integer_vector := rom_vals(W_INIT, W_FILE, NWT, 8);
        variable r : wrom_t;
    begin
        for k in r'range loop r(k) := to_signed(v(k), 8); end loop;
        return r;
    end function;
    impure function init_32(init : integer_vector; f : string) return i32rom_t is
        constant v : integer_vector := rom_vals(init, f, CO, 32);
        variable r : i32rom_t;
    begin
        for k in r'range loop r(k) := to_signed(v(k), 32); end loop;
        return r;
    end function;

    constant WROM : wrom_t   := init_w;
    constant BROM : i32rom_t := init_32(B_INIT, B_FILE);
    constant MROM : i32rom_t := init_32(M_INIT, M_FILE);
    constant SROM : i32rom_t := init_32(S_INIT, S_FILE);

    signal xram : xram_t;
    type state_t is (LOAD, INIT, MAC, RQ1, RQ2, EMIT);   -- RQ1/RQ2: pipelined requantisation
    signal state : state_t := LOAD;
    signal ld    : natural range 0 to NX - 1 := 0;
    -- output position, its phase (oy + PY = qy*SY + ry, ox + PX = qx*SX + rx) and channel
    signal oy    : natural range 0 to OH - 1 := 0;
    signal ox    : natural range 0 to OW - 1 := 0;
    signal oc    : natural range 0 to CO - 1 := 0;
    signal qy    : natural range 0 to QYM := QY0;
    signal ry    : natural range 0 to SY - 1 := RY0;
    signal qx    : natural range 0 to QXM := QX0;
    signal rx    : natural range 0 to SX - 1 := RX0;
    signal empty : std_logic := '0';                  -- no tap of the right phase for this position
    -- tap counters: ky, kx step by SY, SX; iy, ix are the matching input coordinates
    signal ky    : natural range 0 to KH + SY := 0;
    signal kx    : natural range 0 to KW + SX := 0;
    signal ic    : natural range 0 to CI - 1 := 0;
    signal iy    : integer range -KH - 1 to QYM := 0;
    signal ix    : integer range -KW - 1 to QXM := 0;
    signal issuing : std_logic := '0';
    signal t_first, t_last : std_logic;
    -- stage 1
    signal s1_v, s1_in, s1_first, s1_last : std_logic := '0';
    signal x_r, w_r : signed(7 downto 0);
    signal acc   : signed(31 downto 0);
    signal prod  : signed(63 downto 0);
    signal ov    : std_logic := '0';
    -- input buffer ports (inferred single-port RAM: one write port in LOAD, one registered read)
    signal xa    : natural range 0 to NX - 1;
    signal wa    : natural range 0 to NWT - 1;
    signal xin   : std_logic;
    signal xwe   : std_logic;
begin
    -- tap addresses of the current counters (combinational, constant multipliers only)
    process (all)
    begin
        if empty = '0' and iy >= 0 and iy < H and ix >= 0 and ix < W then
            xa <= (iy * W + ix) * CI + ic; xin <= '1';
        else
            xa <= 0; xin <= '0';
        end if;
        if empty = '0' and ky < KH and kx < KW then
            wa <= oc * NT + (ky * KW + kx) * CI + ic;
        else
            wa <= 0;
        end if;
    end process;
    t_first <= '1' when ky = ry and kx = rx and ic = 0 else '0';
    t_last  <= '1' when empty = '1' or (ky + SY >= KH and kx + SX >= KW and ic = CI - 1) else '0';

    xwe <= '1' when state = LOAD and in_valid = '1' else '0';
    process (clk)
    begin
        if rising_edge(clk) then
            if xwe = '1' then
                xram(ld) <= signed(in_data);
            end if;
            x_r <= xram(xa);
        end if;
    end process;

    in_ready  <= '1' when state = LOAD else '0';
    out_valid <= ov;

    process (clk)
        variable a, p   : signed(31 downto 0);
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state <= LOAD; ld <= 0; issuing <= '0'; s1_v <= '0'; ov <= '0'; empty <= '0';
                oy <= 0; ox <= 0; oc <= 0; qy <= QY0; ry <= RY0; qx <= QX0; rx <= RX0;
                ky <= 0; kx <= 0; ic <= 0; iy <= 0; ix <= 0;
            else
                -- stage 0 -> 1: address generation and registered memory reads
                s1_in    <= xin;
                w_r      <= WROM(wa);
                s1_v     <= issuing;
                s1_first <= t_first;
                s1_last  <= t_last;

                case state is
                    when LOAD =>
                        if in_valid = '1' then
                            if ld = NX - 1 then
                                ld <= 0; state <= INIT;
                            else
                                ld <= ld + 1;
                            end if;
                        end if;

                    when INIT =>                              -- first tap of a new output position
                        ky <= ry; kx <= rx; ic <= 0; iy <= qy; ix <= qx;
                        if ry >= KH or rx >= KW then empty <= '1'; else empty <= '0'; end if;
                        issuing <= '1'; state <= MAC;

                    when MAC =>
                        if issuing = '1' then                -- advance the tap counters
                            if t_last = '1' then             -- rewind for the next channel
                                ky <= ry; kx <= rx; ic <= 0; iy <= qy; ix <= qx; issuing <= '0';
                            elsif ic /= CI - 1 then
                                ic <= ic + 1;
                            else
                                ic <= 0;
                                if kx + SX < KW then
                                    kx <= kx + SX; ix <= ix - 1;
                                else
                                    kx <= rx; ix <= qx; ky <= ky + SY; iy <= iy - 1;
                                end if;
                            end if;
                        end if;
                        if s1_v = '1' then                   -- stage 2: accumulate
                            if s1_in = '1' then
                                p := resize((resize(x_r, 10) + IN_OFF) * w_r, 32);
                            else
                                p := (others => '0');
                            end if;
                            if s1_first = '1' then
                                a := BROM(oc) + p;
                            else
                                a := acc + p;
                            end if;
                            acc <= a;
                            if s1_last = '1' then
                                state <= RQ1;
                            end if;
                        end if;

                    when RQ1 =>
                        prod <= rq_mul(acc, MROM(oc), to_integer(SROM(oc))); state <= RQ2;

                    when RQ2 =>
                        out_data <= std_logic_vector(rq_fin(prod, to_integer(SROM(oc)), OUT_OFF, ACT_MIN, ACT_MAX));
                        ov <= '1'; state <= EMIT;

                    when EMIT =>
                        if out_ready = '1' then
                            ov <= '0';
                            if oc = CO - 1 then
                                oc <= 0;
                                if ox = OW - 1 then
                                    ox <= 0; qx <= QX0; rx <= RX0;
                                    if oy = OH - 1 then
                                        oy <= 0; qy <= QY0; ry <= RY0; state <= LOAD;
                                    else
                                        oy <= oy + 1; state <= INIT;
                                        if ry = SY - 1 then
                                            ry <= 0; qy <= qy + 1;
                                        else
                                            ry <= ry + 1;
                                        end if;
                                    end if;
                                else
                                    ox <= ox + 1; state <= INIT;
                                    if rx = SX - 1 then
                                        rx <= 0; qx <= qx + 1;
                                    else
                                        rx <= rx + 1;
                                    end if;
                                end if;
                            else
                                oc <= oc + 1; issuing <= '1'; state <= MAC;
                            end if;
                        end if;
                end case;
            end if;
        end if;
    end process;
end architecture;
