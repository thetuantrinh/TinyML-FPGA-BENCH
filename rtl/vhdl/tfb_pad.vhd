-- CMSIS-NN compatible int8 constant padding of a 4-D NHWC tensor (arm_pad_s8). Golden: golden/tfb/cmsis.py pad_s8.
--   in : D0*D1*D2*D3 int8 values (row-major, D3 fastest) form one frame
--   out: O0*O1*O2*O3 int8 values, Oi = PREi + Di + POSTi; position (c0..c3) is in[c - PRE] when
--        PREi <= ci < PREi + Di on every axis, else PAD_VAL.
-- Streaming, no tensor buffer: output index counters walk the padded tensor; pad positions emit PAD_VAL without
-- consuming input, interior positions pass one input beat through a registered output stage.
-- in_ready = (current position is interior) and (output register free or being read).
-- Cycles per frame: O0*O1*O2*O3 (one output beat per cycle without stalls).
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity tfb_pad is
    generic (
        D0, D1, D2, D3         : positive := 1;
        PRE0, PRE1, PRE2, PRE3 : natural  := 0;
        POST0, POST1, POST2, POST3 : natural := 0;
        PAD_VAL                : integer  := 0);
    port (
        clk, rst  : in  std_logic;
        in_valid  : in  std_logic;
        in_ready  : out std_logic;
        in_data   : in  std_logic_vector(7 downto 0);
        out_valid : out std_logic;
        out_ready : in  std_logic;
        out_data  : out std_logic_vector(7 downto 0));
end entity;

architecture rtl of tfb_pad is
    constant O0 : positive := PRE0 + D0 + POST0;
    constant O1 : positive := PRE1 + D1 + POST1;
    constant O2 : positive := PRE2 + D2 + POST2;
    constant O3 : positive := PRE3 + D3 + POST3;
    signal c0 : natural range 0 to O0 - 1 := 0;
    signal c1 : natural range 0 to O1 - 1 := 0;
    signal c2 : natural range 0 to O2 - 1 := 0;
    signal c3 : natural range 0 to O3 - 1 := 0;
    signal inner, can, take : std_logic;
    signal ov : std_logic := '0';
begin
    inner <= '1' when c0 >= PRE0 and c0 < PRE0 + D0 and c1 >= PRE1 and c1 < PRE1 + D1 and
                      c2 >= PRE2 and c2 < PRE2 + D2 and c3 >= PRE3 and c3 < PRE3 + D3 else '0';
    can   <= (not ov) or out_ready;                          -- output register can be loaded this cycle
    take  <= can and ((not inner) or in_valid);              -- one output position is produced this cycle
    in_ready  <= inner and can;
    out_valid <= ov;

    process (clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                ov <= '0'; c0 <= 0; c1 <= 0; c2 <= 0; c3 <= 0;
            else
                if out_ready = '1' then
                    ov <= '0';
                end if;
                if take = '1' then
                    ov <= '1';
                    if inner = '1' then
                        out_data <= in_data;
                    else
                        out_data <= std_logic_vector(to_signed(PAD_VAL, 8));
                    end if;
                    if c3 = O3 - 1 then
                        c3 <= 0;
                        if c2 = O2 - 1 then
                            c2 <= 0;
                            if c1 = O1 - 1 then
                                c1 <= 0;
                                if c0 = O0 - 1 then
                                    c0 <= 0;
                                else
                                    c0 <= c0 + 1;
                                end if;
                            else
                                c1 <= c1 + 1;
                            end if;
                        else
                            c2 <= c2 + 1;
                        end if;
                    else
                        c3 <= c3 + 1;
                    end if;
                end if;
            end if;
        end if;
    end process;
end architecture;
