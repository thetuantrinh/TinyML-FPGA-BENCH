-- CMSIS-NN compatible int8 elementwise maximum / minimum. MODE 0 = arm_maximum_s8, MODE 1 = arm_minimum_s8.
-- Golden: golden/tfb/cmsis.py maximum_s8 / minimum_s8 (same shape; broadcasting is done by the host
-- repeating values).
--   in : one beat = one element pair, lane 0 (bits 7..0) = a, lane 1 (bits 15..8) = b
--   out: max(a, b) or min(a, b), one int8 per input beat
-- Throughput 1 element per cycle, latency 1 cycle.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity tfb_minmax is
    generic (MODE : natural := 0);
    port (
        clk, rst  : in  std_logic;
        in_valid  : in  std_logic;
        in_ready  : out std_logic;
        in_data   : in  std_logic_vector(15 downto 0);
        out_valid : out std_logic;
        out_ready : in  std_logic;
        out_data  : out std_logic_vector(7 downto 0));
end entity;

architecture rtl of tfb_minmax is
    signal ov : std_logic := '0';
begin
    in_ready  <= (not ov) or out_ready;
    out_valid <= ov;

    process (clk)
        variable a, b : signed(7 downto 0);
    begin
        if rising_edge(clk) then
            if rst = '1' then
                ov <= '0';
            elsif in_valid = '1' and ((not ov) or out_ready) = '1' then
                a := signed(in_data(7 downto 0));
                b := signed(in_data(15 downto 8));
                if (MODE = 0 and b > a) or (MODE /= 0 and b < a) then
                    out_data <= std_logic_vector(b);
                else
                    out_data <= std_logic_vector(a);
                end if;
                ov <= '1';
            elsif out_ready = '1' then
                ov <= '0';
            end if;
        end if;
    end process;
end architecture;
