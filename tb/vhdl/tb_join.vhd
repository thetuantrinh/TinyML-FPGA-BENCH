-- File-driven testbench for tfb_join with concurrent independently-stalled A and B input streams.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;

entity tb_join is
    generic (VEC : string := "."; NEXP : natural := 1; STALL : natural := 1;
             NA : positive := 1; NB : positive := 1; MODE : natural := 0);
end entity;

architecture sim of tb_join is
    signal clk : std_logic := '0';
    signal rst : std_logic := '1';
    signal a_valid, a_ready, b_valid, b_ready, out_valid, out_ready : std_logic := '0';
    signal a_data, b_data : std_logic_vector(7 downto 0) := (others => '0');
    signal out_data : std_logic_vector(15 downto 0);
    signal lfsr : std_logic_vector(15 downto 0) := x"ACE1";
begin
    clk <= not clk after 5 ns;
    dut : entity work.tfb_join
        generic map (NA => NA, NB => NB, MODE => MODE)
        port map (clk => clk, rst => rst,
                  a_valid => a_valid, a_ready => a_ready, a_data => a_data,
                  b_valid => b_valid, b_ready => b_ready, b_data => b_data,
                  out_valid => out_valid, out_ready => out_ready, out_data => out_data);

    process (clk) begin
        if rising_edge(clk) then
            lfsr <= lfsr(14 downto 0) & (lfsr(15) xor lfsr(13) xor lfsr(12) xor lfsr(10));
        end if;
    end process;
    out_ready <= '1' when STALL = 0 or lfsr(3) = '1' or lfsr(7) = '1' else '0';

    -- in.txt stores each frame as NA lines for stream A followed by NB lines for stream B.
    -- drive_a and drive_b run concurrently with distinct stall patterns.
    drive_a : process
        file fi : text open read_mode is VEC & "/in.txt";
        variable l : line;
        variable v : integer;
    begin
        rst <= '1'; wait until rising_edge(clk); wait until rising_edge(clk); rst <= '0';
        while not endfile(fi) loop
            for i in 0 to NA - 1 loop
                exit when endfile(fi);
                readline(fi, l);
                read(l, v);
                a_data <= std_logic_vector(to_signed(v, 8));
                if STALL /= 0 then
                    while lfsr(5) = '1' and lfsr(9) = '1' loop wait until rising_edge(clk); end loop;
                end if;
                a_valid <= '1';
                wait until rising_edge(clk) and a_ready = '1';
                a_valid <= '0';
            end loop;
            for i in 0 to NB - 1 loop
                exit when endfile(fi);
                readline(fi, l);
            end loop;
        end loop;
        wait;
    end process;

    drive_b : process
        file fi : text open read_mode is VEC & "/in.txt";
        variable l : line;
        variable v : integer;
    begin
        wait until rising_edge(clk); wait until rising_edge(clk);
        while not endfile(fi) loop
            for i in 0 to NA - 1 loop
                exit when endfile(fi);
                readline(fi, l);
            end loop;
            for i in 0 to NB - 1 loop
                exit when endfile(fi);
                readline(fi, l);
                read(l, v);
                b_data <= std_logic_vector(to_signed(v, 8));
                if STALL /= 0 then
                    while lfsr(4) = '1' and lfsr(10) = '1' loop wait until rising_edge(clk); end loop;
                end if;
                b_valid <= '1';
                wait until rising_edge(clk) and b_ready = '1';
                b_valid <= '0';
            end loop;
        end loop;
        wait;
    end process;

    collect : process
        file fo : text open write_mode is VEC & "/out_vhdl.txt";
        variable l : line;
        variable n : natural := 0;
    begin
        while n < NEXP loop
            wait until rising_edge(clk);
            if out_valid = '1' and out_ready = '1' then
                if MODE = 0 then
                    write(l, to_integer(signed(out_data(7 downto 0))));
                    write(l, string'(" "));
                    write(l, to_integer(signed(out_data(15 downto 8))));
                else
                    assert out_data(15 downto 8) = x"00" report "upper lane non-zero in cat mode" severity failure;
                    write(l, to_integer(signed(out_data(7 downto 0))));
                end if;
                writeline(fo, l);
                n := n + 1;
            end if;
        end loop;
        report "TB_DONE outputs=" & integer'image(n);
        std.env.finish;
    end process;

    watchdog : process begin
        wait for 200 ms;
        report "TB_TIMEOUT" severity failure;
    end process;
end architecture;
