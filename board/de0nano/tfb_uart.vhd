-- Minimal 8N1 UART receiver and transmitter for the board harness (CLKS = clock cycles per bit).
library ieee;
use ieee.std_logic_1164.all;

entity tfb_uart_rx is
    generic (CLKS : positive := 434);
    port (clk, rst : in std_logic; rxd : in std_logic;
          valid : out std_logic; data : out std_logic_vector(7 downto 0));
end entity;

architecture rtl of tfb_uart_rx is
    signal s0, s1 : std_logic := '1';                     -- synchroniser
    signal cnt    : natural range 0 to CLKS - 1 := 0;
    signal bitn   : natural range 0 to 9 := 0;
    signal busy   : std_logic := '0';
    signal sh     : std_logic_vector(7 downto 0) := (others => '0');
begin
    process (clk)
    begin
        if rising_edge(clk) then
            s0 <= rxd; s1 <= s0; valid <= '0';
            if rst = '1' then
                busy <= '0'; cnt <= 0; bitn <= 0;
            elsif busy = '0' then
                if s1 = '0' then busy <= '1'; cnt <= CLKS / 2; bitn <= 0; end if;   -- start bit edge
            elsif cnt = CLKS - 1 then
                cnt <= 0;
                if bitn = 0 then                                   -- middle of the start bit
                    if s1 = '1' then busy <= '0'; else bitn <= 1; end if;
                elsif bitn <= 8 then
                    sh <= s1 & sh(7 downto 1); bitn <= bitn + 1;
                else                                               -- stop bit
                    busy <= '0';
                    if s1 = '1' then valid <= '1'; data <= sh; end if;
                end if;
            else
                cnt <= cnt + 1;
            end if;
        end if;
    end process;
end architecture;

library ieee;
use ieee.std_logic_1164.all;

entity tfb_uart_tx is
    generic (CLKS : positive := 434);
    port (clk, rst : in std_logic; start : in std_logic; data : in std_logic_vector(7 downto 0);
          busy : out std_logic; txd : out std_logic);
end entity;

architecture rtl of tfb_uart_tx is
    signal cnt  : natural range 0 to CLKS - 1 := 0;
    signal bitn : natural range 0 to 10 := 0;
    signal sh   : std_logic_vector(9 downto 0) := (others => '1');
    signal b    : std_logic := '0';
begin
    busy <= b;
    txd  <= sh(0) when b = '1' else '1';
    process (clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                b <= '0'; cnt <= 0; bitn <= 0;
            elsif b = '0' then
                if start = '1' then sh <= '1' & data & '0'; b <= '1'; cnt <= 0; bitn <= 0; end if;
            elsif cnt = CLKS - 1 then
                cnt <= 0; sh <= '1' & sh(9 downto 1);
                if bitn = 9 then b <= '0'; else bitn <= bitn + 1; end if;
            else
                cnt <= cnt + 1;
            end if;
        end if;
    end process;
end architecture;
