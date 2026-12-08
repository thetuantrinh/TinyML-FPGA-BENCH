-- Stream fork: one input stream to two consumers (graph branches). A beat is consumed once both outputs have
-- taken it; each output may take it in a different cycle (per-output "done" flags). No storage, no latency.
library ieee;
use ieee.std_logic_1164.all;

entity tfb_fork is
    generic (WIDTH : positive := 8);
    port (
        clk, rst   : in  std_logic;
        in_valid   : in  std_logic;
        in_ready   : out std_logic;
        in_data    : in  std_logic_vector(WIDTH - 1 downto 0);
        a_valid    : out std_logic;
        a_ready    : in  std_logic;
        a_data     : out std_logic_vector(WIDTH - 1 downto 0);
        b_valid    : out std_logic;
        b_ready    : in  std_logic;
        b_data     : out std_logic_vector(WIDTH - 1 downto 0));
end entity;

architecture rtl of tfb_fork is
    signal da, db : std_logic := '0';     -- output already took the current beat
    signal go     : std_logic;
begin
    a_valid  <= in_valid and not da;
    b_valid  <= in_valid and not db;
    a_data   <= in_data;
    b_data   <= in_data;
    go       <= in_valid and (da or a_ready) and (db or b_ready);
    in_ready <= (da or a_ready) and (db or b_ready);
    process (clk)
    begin
        if rising_edge(clk) then
            if rst = '1' or go = '1' then
                da <= '0'; db <= '0';
            else
                if in_valid = '1' and a_ready = '1' then da <= '1'; end if;
                if in_valid = '1' and b_ready = '1' then db <= '1'; end if;
            end if;
        end if;
    end process;
end architecture;
