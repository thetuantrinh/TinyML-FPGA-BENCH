-- Two-input stream join (graph merge point). Stores one frame of each input (NA and NB int8, two inferred RAMs,
-- both inputs accepted concurrently, so branches of any latency rejoin without deadlock), then emits:
--   MODE 0 (zip, NA = NB): NA beats of 2 lanes (lane 0 = A[i], lane 1 = B[i]) for tfb_add / tfb_mul / tfb_minmax
--   MODE 1 (cat):          NA + NB beats of 1 lane (A then B) in lane 0, for tfb_concat
-- Cycles per frame: max(NA, NB) load + NA (zip) or NA + NB (cat) + 1 + output stalls.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity tfb_join is
    generic (NA : positive := 1; NB : positive := 1; MODE : natural := 0);
    port (
        clk, rst  : in  std_logic;
        a_valid   : in  std_logic;
        a_ready   : out std_logic;
        a_data    : in  std_logic_vector(7 downto 0);
        b_valid   : in  std_logic;
        b_ready   : out std_logic;
        b_data    : in  std_logic_vector(7 downto 0);
        out_valid : out std_logic;
        out_ready : in  std_logic;
        out_data  : out std_logic_vector(15 downto 0));
end entity;

architecture rtl of tfb_join is
    type ram_a_t is array (0 to NA - 1) of std_logic_vector(7 downto 0);
    type ram_b_t is array (0 to NB - 1) of std_logic_vector(7 downto 0);
    constant NOUT : positive := NA + MODE * NB;    -- output beats per frame
    signal ram_a  : ram_a_t;
    signal ram_b  : ram_b_t;
    signal wa     : natural range 0 to NA - 1 := 0;
    signal wb     : natural range 0 to NB - 1 := 0;
    signal fa, fb : std_logic := '0';              -- frame of A / B stored
    signal ra     : natural range 0 to NA - 1 := 0;
    signal rb     : natural range 0 to NB - 1 := 0;
    signal oc     : natural range 0 to NOUT - 1 := 0;
    signal rda, rdb : std_logic_vector(7 downto 0);
    signal emit   : std_logic := '0';              -- emitting (both frames stored, read data primed)
    signal ov     : std_logic := '0';
    signal adv    : std_logic;                     -- an output beat is produced this cycle
    signal sel_b  : std_logic;                     -- cat mode: current beat comes from B
    signal nra    : natural range 0 to NA - 1;
    signal nrb    : natural range 0 to NB - 1;
begin
    a_ready   <= not fa;
    b_ready   <= not fb;
    out_valid <= ov;
    adv       <= emit and ((not ov) or out_ready);
    sel_b     <= '1' when MODE = 1 and oc >= NA else '0';
    -- next read addresses: zip advances both, cat advances A then B
    nra <= ra + 1 when adv = '1' and sel_b = '0' and ra /= NA - 1 else 0 when adv = '1' and sel_b = '0' else ra;
    nrb <= rb + 1 when adv = '1' and (MODE = 0 or sel_b = '1') and rb /= NB - 1
           else 0 when adv = '1' and (MODE = 0 or sel_b = '1') else rb;

    process (clk)
    begin
        if rising_edge(clk) then
            if fa = '0' and a_valid = '1' then ram_a(wa) <= a_data; end if;
            if fb = '0' and b_valid = '1' then ram_b(wb) <= b_data; end if;
            rda <= ram_a(nra);
            rdb <= ram_b(nrb);
        end if;
    end process;

    process (clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                wa <= 0; wb <= 0; fa <= '0'; fb <= '0'; ra <= 0; rb <= 0; oc <= 0; emit <= '0'; ov <= '0';
            else
                if fa = '0' and a_valid = '1' then
                    if wa = NA - 1 then wa <= 0; fa <= '1'; else wa <= wa + 1; end if;
                end if;
                if fb = '0' and b_valid = '1' then
                    if wb = NB - 1 then wb <= 0; fb <= '1'; else wb <= wb + 1; end if;
                end if;
                if emit = '0' and fa = '1' and fb = '1' then
                    emit <= '1';                     -- rda/rdb hold element 0 (read in the previous cycle)
                end if;
                if out_ready = '1' then
                    ov <= '0';
                end if;
                if adv = '1' then
                    ov <= '1';
                    if MODE = 0 then
                        out_data <= rdb & rda;
                    elsif sel_b = '1' then
                        out_data <= x"00" & rdb;
                    else
                        out_data <= x"00" & rda;
                    end if;
                    ra <= nra; rb <= nrb;
                    if oc = NOUT - 1 then
                        oc <= 0; emit <= '0'; fa <= '0'; fb <= '0';
                    else
                        oc <= oc + 1;
                    end if;
                end if;
            end if;
        end if;
    end process;
end architecture;
