-- CMSIS-NN compatible int8 4-D transpose (arm_transpose_s8). Golden: golden/tfb/cmsis.py transpose_s8.
--   in : D0*D1*D2*D3 int8 values (row-major, D3 fastest) form one frame
--   out: the transposed tensor, row-major, output dim i = input dim P(i)  (e.g. P = 0,3,1,2: NHWC -> NCHW)
-- The frame is stored in an inferred RAM (one write port, one registered read), then read back by a permuted
-- address generator: output counters c0..c3 with per-level base addresses advanced by the constant input strides
-- of the permuted axes (additions only, no runtime multiply/divide). The read address is the counters' next value
-- when the output advances (look-ahead), so the registered RAM output always holds the element of the current
-- counters and back-pressure on out_ready just holds the address.
-- Cycles per frame: N load beats + N output beats + 1 (N = D0*D1*D2*D3), without stalls.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity tfb_transpose is
    generic (
        D0, D1, D2, D3 : positive := 1;
        P0             : natural  := 0;
        P1             : natural  := 1;
        P2             : natural  := 2;
        P3             : natural  := 3);
    port (
        clk, rst  : in  std_logic;
        in_valid  : in  std_logic;
        in_ready  : out std_logic;
        in_data   : in  std_logic_vector(7 downto 0);
        out_valid : out std_logic;
        out_ready : in  std_logic;
        out_data  : out std_logic_vector(7 downto 0));
end entity;

architecture rtl of tfb_transpose is
    constant N    : positive := D0 * D1 * D2 * D3;
    type ivec4 is array (0 to 3) of natural;
    constant DIM  : ivec4 := (D0, D1, D2, D3);
    constant STR  : ivec4 := (D1 * D2 * D3, D2 * D3, D3, 1);       -- input strides
    constant O0   : positive := DIM(P0);
    constant O1   : positive := DIM(P1);
    constant O2   : positive := DIM(P2);
    constant O3   : positive := DIM(P3);
    constant ST0  : natural := STR(P0);
    constant ST1  : natural := STR(P1);
    constant ST2  : natural := STR(P2);
    constant ST3  : natural := STR(P3);

    type ram_t is array (0 to N - 1) of std_logic_vector(7 downto 0);
    signal ram : ram_t;
    signal rd  : std_logic_vector(7 downto 0);

    type state_t is (LOAD, EMIT);
    signal state : state_t := LOAD;
    signal ld    : natural range 0 to N - 1 := 0;
    signal c0    : natural range 0 to O0 - 1 := 0;
    signal c1    : natural range 0 to O1 - 1 := 0;
    signal c2    : natural range 0 to O2 - 1 := 0;
    signal c3    : natural range 0 to O3 - 1 := 0;
    signal b0, b1, b2, a3 : natural range 0 to N - 1 := 0;     -- base addresses per level, current address
    -- next values of the walker (valid when adv = '1')
    signal n0    : natural range 0 to O0 - 1;
    signal n1    : natural range 0 to O1 - 1;
    signal n2    : natural range 0 to O2 - 1;
    signal n3    : natural range 0 to O3 - 1;
    signal nb0, nb1, nb2, na3 : natural range 0 to N - 1;
    signal last  : std_logic;
    signal rv    : std_logic := '0';          -- rd holds the element of the current counters
    signal ov    : std_logic := '0';
    signal can, adv, we : std_logic;
    signal raddr    : natural range 0 to N - 1;
begin
    last <= '1' when c0 = O0 - 1 and c1 = O1 - 1 and c2 = O2 - 1 and c3 = O3 - 1 else '0';
    can  <= (not ov) or out_ready;
    adv  <= '1' when state = EMIT and rv = '1' and can = '1' else '0';
    we   <= '1' when state = LOAD and in_valid = '1' else '0';
    in_ready  <= '1' when state = LOAD else '0';
    out_valid <= ov;

    -- permuted address generator: next counters and addresses
    process (all)
    begin
        n0 <= c0; n1 <= c1; n2 <= c2; n3 <= c3; nb0 <= b0; nb1 <= b1; nb2 <= b2; na3 <= a3;
        if c3 /= O3 - 1 then
            n3 <= c3 + 1; na3 <= a3 + ST3;
        else
            n3 <= 0;
            if c2 /= O2 - 1 then
                n2 <= c2 + 1; nb2 <= b2 + ST2; na3 <= b2 + ST2;
            else
                n2 <= 0;
                if c1 /= O1 - 1 then
                    n1 <= c1 + 1; nb1 <= b1 + ST1; nb2 <= b1 + ST1; na3 <= b1 + ST1;
                else
                    n1 <= 0;
                    if c0 /= O0 - 1 then
                        n0 <= c0 + 1; nb0 <= b0 + ST0; nb1 <= b0 + ST0; nb2 <= b0 + ST0; na3 <= b0 + ST0;
                    else
                        n0 <= 0; nb0 <= 0; nb1 <= 0; nb2 <= 0; na3 <= 0;
                    end if;
                end if;
            end if;
        end if;
    end process;
    raddr <= na3 when adv = '1' else a3;

    -- frame buffer: inferred RAM, one write port, registered read
    process (clk)
    begin
        if rising_edge(clk) then
            if we = '1' then
                ram(ld) <= in_data;
            end if;
            rd <= ram(raddr);
        end if;
    end process;

    process (clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state <= LOAD; ld <= 0; rv <= '0'; ov <= '0';
                c0 <= 0; c1 <= 0; c2 <= 0; c3 <= 0; b0 <= 0; b1 <= 0; b2 <= 0; a3 <= 0;
            else
                if out_ready = '1' then
                    ov <= '0';
                end if;
                case state is
                    when LOAD =>
                        if in_valid = '1' then
                            if ld = N - 1 then
                                ld <= 0; state <= EMIT;
                            else
                                ld <= ld + 1;
                            end if;
                        end if;
                    when EMIT =>
                        rv <= '1';                                   -- first cycle: RAM read of element 0
                        if adv = '1' then
                            out_data <= rd; ov <= '1';
                            c0 <= n0; c1 <= n1; c2 <= n2; c3 <= n3;
                            b0 <= nb0; b1 <= nb1; b2 <= nb2; a3 <= na3;
                            if last = '1' then
                                rv <= '0'; state <= LOAD;
                            end if;
                        end if;
                end case;
            end if;
        end if;
    end process;
end architecture;
