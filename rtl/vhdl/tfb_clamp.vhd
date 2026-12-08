-- int8 clamp / fused activation: y = clamp(x, LO, HI). Covers arm_relu_q7 (LO = 0, HI = 127),
-- arm_relu6_s8 (LO = 0, HI = 6) and any fused activation range. Golden: golden/tfb/cmsis.py relu_q7 / relu6_s8,
-- np.clip for other ranges.
--   in : one int8 per beat;  out: one int8 per beat
-- Throughput 1 element per cycle, latency 1 cycle.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity tfb_clamp is
    generic (LO : integer := -128; HI : integer := 127);
    port (
        clk, rst  : in  std_logic;
        in_valid  : in  std_logic;
        in_ready  : out std_logic;
        in_data   : in  std_logic_vector(7 downto 0);
        out_valid : out std_logic;
        out_ready : in  std_logic;
        out_data  : out std_logic_vector(7 downto 0));
end entity;

architecture rtl of tfb_clamp is
    signal ov : std_logic := '0';
begin
    in_ready  <= (not ov) or out_ready;
    out_valid <= ov;

    process (clk)
        variable x : signed(7 downto 0);
    begin
        if rising_edge(clk) then
            if rst = '1' then
                ov <= '0';
            elsif in_valid = '1' and ((not ov) or out_ready) = '1' then
                x := signed(in_data);
                if x < LO then
                    x := to_signed(LO, 8);
                elsif x > HI then
                    x := to_signed(HI, 8);
                end if;
                out_data <= std_logic_vector(x);
                ov <= '1';
            elsif out_ready = '1' then
                ov <= '0';
            end if;
        end if;
    end process;
end architecture;
