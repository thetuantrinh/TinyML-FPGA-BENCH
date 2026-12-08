-- Streaming requantisation: one int32 accumulator in, one int8 out. Golden: golden/tfb/quant.py
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.tfb_pkg.all;

entity tfb_requant is
    generic (M : integer := 1; S : natural := 0; ZP : integer := 0; LO : integer := -128; HI : integer := 127);
    port (
        clk, rst  : in  std_logic;
        in_valid  : in  std_logic;
        in_ready  : out std_logic;
        in_data   : in  signed(31 downto 0);
        out_valid : out std_logic;
        out_ready : in  std_logic;
        out_data  : out signed(7 downto 0));
end entity;

architecture rtl of tfb_requant is
    signal ov : std_logic := '0';
begin
    in_ready  <= (not ov) or out_ready;
    out_valid <= ov;

    process (clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                ov <= '0';
            elsif in_valid = '1' and ((not ov) or out_ready) = '1' then
                out_data <= requant(in_data, M, S, ZP, LO, HI);
                ov       <= '1';
            elsif out_ready = '1' then
                ov <= '0';
            end if;
        end if;
    end process;
end architecture;
