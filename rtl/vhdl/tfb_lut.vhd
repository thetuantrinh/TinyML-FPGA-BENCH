-- int8 -> int8 lookup table: any elementwise unary op (Logistic, Tanh, Elu, HardSwish, LeakyRelu, Abs, Neg, Rsqrt,
-- Relu/Relu6 with requantisation, Quantize int8->int8). The 256-entry table is exact by construction: the compiler
-- evaluates the TFLite reference kernel on all 256 inputs. LUT_FILE: 256 bytes, entry k is the output for x = k - 128.
-- Throughput 1 element/cycle, latency 1.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.tfb_pkg.all;

entity tfb_lut is
    generic (LUT_FILE : string := "lut.mem"; LUT_INIT : integer_vector := NO_INIT);
    port (
        clk, rst  : in  std_logic;
        in_valid  : in  std_logic;
        in_ready  : out std_logic;
        in_data   : in  std_logic_vector(7 downto 0);
        out_valid : out std_logic;
        out_ready : in  std_logic;
        out_data  : out std_logic_vector(7 downto 0));
end entity;

architecture rtl of tfb_lut is
    type rom_t is array (0 to 255) of std_logic_vector(7 downto 0);
    impure function init return rom_t is
        constant v : integer_vector := rom_vals(LUT_INIT, LUT_FILE, 256, 8);
        variable r : rom_t;
    begin
        for k in r'range loop r(k) := std_logic_vector(to_signed(v(k), 8)); end loop;
        return r;
    end function;
    constant ROM : rom_t := init;
    signal ov    : std_logic := '0';
    signal rdy   : std_logic;
begin
    rdy       <= (not ov) or out_ready;
    in_ready  <= rdy;
    out_valid <= ov;
    process (clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                ov <= '0';
            elsif rdy = '1' then
                ov <= in_valid;
                if in_valid = '1' then
                    out_data <= ROM(to_integer(unsigned(not in_data(7) & in_data(6 downto 0))));   -- x + 128
                end if;
            end if;
        end if;
    end process;
end architecture;
