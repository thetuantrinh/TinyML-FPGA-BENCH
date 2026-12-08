-- CMSIS-NN compatible int8 elementwise multiply (arm_elementwise_mul_s8). Golden: golden/tfb/cmsis.py elementwise_mul_s8.
--   in : one beat = one element pair, lane 0 (bits 7..0) = a, lane 1 (bits 15..8) = b
--   out: one int8 per input beat
--   y = clamp(requant((a + A_OFF) * (b + B_OFF), OUT_MULT, OUT_SHIFT) + OUT_OFF, ACT_MIN, ACT_MAX)
-- Two-stage pipeline (stage 1: product register, stage 2: requantisation into the output register) with a
-- global enable: throughput 1 element per cycle, latency 2 cycles; it stalls only when the output is full and
-- out_ready is low.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.tfb_pkg.all;

entity tfb_mul is
    generic (
        A_OFF, B_OFF        : integer := 0;
        OUT_OFF             : integer := 0;
        OUT_MULT, OUT_SHIFT : integer := 0;
        ACT_MIN             : integer := -128;
        ACT_MAX             : integer := 127);
    port (
        clk, rst  : in  std_logic;
        in_valid  : in  std_logic;
        in_ready  : out std_logic;
        in_data   : in  std_logic_vector(15 downto 0);
        out_valid : out std_logic;
        out_ready : in  std_logic;
        out_data  : out std_logic_vector(7 downto 0));
end entity;

architecture rtl of tfb_mul is
    signal en     : std_logic;
    signal v1, ov : std_logic := '0';
    signal p_r    : signed(31 downto 0);
begin
    en        <= (not ov) or out_ready;               -- the pipeline advances
    in_ready  <= en;
    out_valid <= ov;

    process (clk)
        variable xa, xb : signed(9 downto 0);
    begin
        if rising_edge(clk) then
            if rst = '1' then
                v1 <= '0'; ov <= '0';
            elsif en = '1' then
                xa  := resize(signed(in_data(7 downto 0)), 10) + A_OFF;     -- -256..255
                xb  := resize(signed(in_data(15 downto 8)), 10) + B_OFF;
                p_r <= resize(xa * xb, 32);
                v1  <= in_valid;
                out_data <= std_logic_vector(cmsis_out(p_r, to_signed(OUT_MULT, 32), OUT_SHIFT, OUT_OFF,
                                                       ACT_MIN, ACT_MAX));
                ov <= v1;
            end if;
        end if;
    end process;
end architecture;
