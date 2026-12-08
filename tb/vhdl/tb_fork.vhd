-- File-driven testbench for tfb_fork with independent pseudo-random stalls on input and both output streams.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;

entity tb_fork is
    generic (VEC : string := "."; NEXP : natural := 1; STALL : natural := 1; WIDTH : positive := 8);
end entity;

architecture sim of tb_fork is
    signal clk : std_logic := '0';
    signal rst : std_logic := '1';
    signal in_valid, in_ready : std_logic := '0';
    signal a_valid, a_ready, b_valid, b_ready : std_logic := '0';
    signal in_data : std_logic_vector(WIDTH - 1 downto 0) := (others => '0');
    signal a_data, b_data : std_logic_vector(WIDTH - 1 downto 0);
    signal lfsr : std_logic_vector(15 downto 0) := x"ACE1";
begin
    clk <= not clk after 5 ns;
    dut : entity work.tfb_fork
        generic map (WIDTH => WIDTH)
        port map (clk => clk, rst => rst,
                  in_valid => in_valid, in_ready => in_ready, in_data => in_data,
                  a_valid => a_valid, a_ready => a_ready, a_data => a_data,
                  b_valid => b_valid, b_ready => b_ready, b_data => b_data);

    process (clk) begin
        if rising_edge(clk) then
            lfsr <= lfsr(14 downto 0) & (lfsr(15) xor lfsr(13) xor lfsr(12) xor lfsr(10));
        end if;
    end process;

    -- Distinct stall patterns on A and B so one consumer frequently accepts before the other
    a_ready <= '1' when STALL = 0 or lfsr(3) = '1' or lfsr(7) = '1' else '0';
    b_ready <= '1' when STALL = 0 or lfsr(2) = '1' or lfsr(11) = '1' else '0';

    drive : process
        file fi : text open read_mode is VEC & "/in.txt";
        variable l : line;
        variable v : integer;
    begin
        rst <= '1'; wait until rising_edge(clk); wait until rising_edge(clk); rst <= '0';
        while not endfile(fi) loop
            readline(fi, l);
            read(l, v);
            in_data <= std_logic_vector(to_signed(v, WIDTH));
            if STALL /= 0 then
                while lfsr(5) = '1' and lfsr(9) = '1' loop wait until rising_edge(clk); end loop;
            end if;
            in_valid <= '1';
            wait until rising_edge(clk) and in_ready = '1';
            in_valid <= '0';
        end loop;
        wait;
    end process;

    collect : process
        type int_arr_t is array (0 to NEXP - 1) of integer;
        file fo : text open write_mode is VEC & "/out_vhdl.txt";
        variable a_buf, b_buf : int_arr_t := (others => 0);
        variable na, nb : natural := 0;
        variable l : line;
    begin
        while na < NEXP or nb < NEXP loop
            wait until rising_edge(clk);
            if a_valid = '1' and a_ready = '1' then
                assert na < NEXP report "extra beat on stream A" severity failure;
                a_buf(na) := to_integer(signed(a_data));
                na := na + 1;
            end if;
            if b_valid = '1' and b_ready = '1' then
                assert nb < NEXP report "extra beat on stream B" severity failure;
                b_buf(nb) := to_integer(signed(b_data));
                nb := nb + 1;
            end if;
        end loop;
        for k in 0 to NEXP - 1 loop
            write(l, a_buf(k));
            write(l, string'(" "));
            write(l, b_buf(k));
            writeline(fo, l);
        end loop;
        report "TB_DONE outputs=" & integer'image(NEXP);
        std.env.finish;
    end process;

    watchdog : process begin
        wait for 200 ms;
        report "TB_TIMEOUT" severity failure;
    end process;
end architecture;
