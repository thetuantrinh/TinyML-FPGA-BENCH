-- CMSIS-NN compatible int8 batch matrix multiply, one MAC per cycle.
-- Golden: golden/tfb/cmsis.py batch_matmul_s8 (arm_batch_matmul_s8, adj_x = adj_y = false, RHS stored
-- transposed as in TFLM), with N = 1 and H = B. Both operands are runtime tensors (no ROM files); batch
-- broadcasting is left to the host.
--   in : one frame = LHS B*R*K int8 in [b][r][k] order, then RHS B*C*K int8 in [b][c][k] order (one per beat)
--   out: B*R*C int8 in [b][r][c] order (one per beat)
--   acc = sum_k (lhs[b][r][k] + IN_OFF) * (rhs[b][c][k] + FILT_OFF)          (no bias)
--   y   = clamp(cmsis_requant(acc, MULT, SHIFT) + OUT_OFF, ACT_MIN, ACT_MAX)  (per-tensor MULT, SHIFT)
-- LHS and RHS are buffered in two inferred RAMs (one write port, one registered read each).
-- Cycles per frame: B*(R + C)*K load beats + B*R*C*(K + 3) + output handshake stalls.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.tfb_pkg.all;

entity tfb_bmm is
    generic (
        B, R, C, K         : positive := 1;
        IN_OFF, FILT_OFF   : integer  := 0;
        OUT_OFF            : integer  := 0;
        MULT               : integer  := 1073741824;
        SHIFT              : integer  := 0;
        ACT_MIN            : integer  := -128;
        ACT_MAX            : integer  := 127);
    port (
        clk, rst  : in  std_logic;
        in_valid  : in  std_logic;
        in_ready  : out std_logic;
        in_data   : in  std_logic_vector(7 downto 0);
        out_valid : out std_logic;
        out_ready : in  std_logic;
        out_data  : out std_logic_vector(7 downto 0));
end entity;

architecture rtl of tfb_bmm is
    constant NL : positive := B * R * K;
    constant NR : positive := B * C * K;
    constant M32 : signed(31 downto 0) := to_signed(MULT, 32);

    type lram_t is array (0 to NL - 1) of signed(7 downto 0);
    type rram_t is array (0 to NR - 1) of signed(7 downto 0);
    signal lram : lram_t;
    signal rram : rram_t;

    type state_t is (LOAD, MAC, RQ1, RQ2, EMIT);    -- RQ1/RQ2: pipelined requantisation
    signal state : state_t := LOAD;
    signal lhs_ph : std_logic := '1';                -- loading LHS ('1') or RHS ('0')
    signal ll    : natural range 0 to NL - 1 := 0;   -- LHS write address
    signal rl    : natural range 0 to NR - 1 := 0;   -- RHS write address
    signal bi    : natural range 0 to B - 1 := 0;
    signal ri    : natural range 0 to R - 1 := 0;
    signal ci    : natural range 0 to C - 1 := 0;
    signal ki    : natural range 0 to K - 1 := 0;
    signal issuing : std_logic := '0';
    signal s1_v, s1_first, s1_last : std_logic := '0';
    signal l_r, r_r : signed(7 downto 0);
    signal acc   : signed(31 downto 0);
    signal prod  : signed(63 downto 0);
    signal ov    : std_logic := '0';
    signal la    : natural range 0 to NL - 1;
    signal ra    : natural range 0 to NR - 1;
    signal lwe, rwe : std_logic;
begin
    la <= (bi * R + ri) * K + ki;
    ra <= (bi * C + ci) * K + ki;
    lwe <= '1' when state = LOAD and in_valid = '1' and lhs_ph = '1' else '0';
    rwe <= '1' when state = LOAD and in_valid = '1' and lhs_ph = '0' else '0';

    process (clk)
    begin
        if rising_edge(clk) then
            if lwe = '1' then
                lram(ll) <= signed(in_data);
            end if;
            l_r <= lram(la);
        end if;
    end process;

    process (clk)
    begin
        if rising_edge(clk) then
            if rwe = '1' then
                rram(rl) <= signed(in_data);
            end if;
            r_r <= rram(ra);
        end if;
    end process;

    in_ready  <= '1' when state = LOAD else '0';
    out_valid <= ov;

    process (clk)
        variable a, p : signed(31 downto 0);
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state <= LOAD; lhs_ph <= '1'; ll <= 0; rl <= 0; issuing <= '0'; s1_v <= '0'; ov <= '0';
                bi <= 0; ri <= 0; ci <= 0; ki <= 0;
            else
                s1_v     <= issuing;
                if ki = 0 then s1_first <= '1'; else s1_first <= '0'; end if;
                if ki = K - 1 then s1_last <= '1'; else s1_last <= '0'; end if;

                case state is
                    when LOAD =>
                        if in_valid = '1' then
                            if lhs_ph = '1' then
                                if ll = NL - 1 then
                                    ll <= 0; lhs_ph <= '0';
                                else
                                    ll <= ll + 1;
                                end if;
                            else
                                if rl = NR - 1 then
                                    rl <= 0; lhs_ph <= '1'; issuing <= '1'; state <= MAC;
                                else
                                    rl <= rl + 1;
                                end if;
                            end if;
                        end if;

                    when MAC =>
                        if issuing = '1' then
                            if ki = K - 1 then
                                ki <= 0; issuing <= '0';
                            else
                                ki <= ki + 1;
                            end if;
                        end if;
                        if s1_v = '1' then
                            p := resize((resize(l_r, 10) + IN_OFF) * (resize(r_r, 10) + FILT_OFF), 32);
                            if s1_first = '1' then
                                a := p;
                            else
                                a := acc + p;
                            end if;
                            acc <= a;
                            if s1_last = '1' then
                                state <= RQ1;
                            end if;
                        end if;

                    when RQ1 =>
                        prod <= rq_mul(acc, M32, SHIFT); state <= RQ2;

                    when RQ2 =>
                        out_data <= std_logic_vector(rq_fin(prod, SHIFT, OUT_OFF, ACT_MIN, ACT_MAX));
                        ov <= '1'; state <= EMIT;

                    when EMIT =>
                        if out_ready = '1' then
                            ov <= '0'; issuing <= '1'; state <= MAC;
                            if ci = C - 1 then
                                ci <= 0;
                                if ri = R - 1 then
                                    ri <= 0;
                                    if bi = B - 1 then
                                        bi <= 0; issuing <= '0'; state <= LOAD;
                                    else
                                        bi <= bi + 1;
                                    end if;
                                else
                                    ri <= ri + 1;
                                end if;
                            else
                                ci <= ci + 1;
                            end if;
                        end if;
                end case;
            end if;
        end if;
    end process;
end architecture;
