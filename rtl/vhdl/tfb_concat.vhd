-- CMSIS-NN compatible int8 concatenation of two 4-D NHWC tensors along AXIS (arm_concatenation_s8_{w,z,y,x}:
-- AXIS = 0,1,2,3 is CMSIS w,z,y,x). Golden: golden/tfb/cmsis.py concatenation_s8([A, B], AXIS).
--   A has dims A0..A3, B equals A except along AXIS where it has B_AX entries.
--   in : all of A (row-major) followed by all of B (row-major) form one frame
--   out: the concatenated tensor, row-major (dims A0..A3 with A(AXIS) + B_AX along AXIS)
-- Seen row-major, the output is OUTER = prod(A0..A(AXIS-1)) blocks, each an A block of IA = prod(A(AXIS)..A3)
-- values followed by a B block of IB = B_AX * prod(A(AXIS+1)..A3) values. A block 0 and every B block pass
-- straight through a registered output stage; only A blocks 1..OUTER-1 (NA - IA values) are buffered, in an
-- inferred RAM (one write port, one registered read) written and read sequentially. The read address is the
-- next pointer when the output advances (look-ahead), so back-pressure just holds the address.
-- Phases per frame: PA (NA beats: block A0 out, rest stored), then OUTER x { PB (IB pass-through), RDA (IA reads) }
-- with the final RDA omitted. Cycles per frame: 2*NA + NB - IA (NA = A0*A1*A2*A3, NB = OUTER*IB), without stalls.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.tfb_pkg.all;

entity tfb_concat is
    generic (
        A0, A1, A2, A3 : positive := 1;
        B_AX           : positive := 1;
        AXIS           : natural  := 3);
    port (
        clk, rst  : in  std_logic;
        in_valid  : in  std_logic;
        in_ready  : out std_logic;
        in_data   : in  std_logic_vector(7 downto 0);
        out_valid : out std_logic;
        out_ready : in  std_logic;
        out_data  : out std_logic_vector(7 downto 0));
end entity;

architecture rtl of tfb_concat is
    type ivec4 is array (0 to 3) of positive;
    constant AD : ivec4 := (A0, A1, A2, A3);
    function prod(lo, hi : integer) return positive is      -- product of AD(lo..hi), 1 if empty
        variable r : positive := 1;
    begin
        for i in 0 to 3 loop
            if i >= lo and i <= hi then r := r * AD(i); end if;
        end loop;
        return r;
    end function;
    constant OUTER : positive := prod(0, AXIS - 1);
    constant INNER : positive := prod(AXIS + 1, 3);
    constant IA    : positive := AD(AXIS) * INNER;
    constant IB    : positive := B_AX * INNER;
    constant NA    : positive := OUTER * IA;
    constant NR    : positive := imax(NA - IA, 1);         -- buffered values (RAM depth)

    type ram_t is array (0 to NR - 1) of std_logic_vector(7 downto 0);
    signal ram : ram_t;
    signal rd  : std_logic_vector(7 downto 0);

    type state_t is (PA, PB, RDA);
    signal state : state_t := PA;
    signal acnt    : natural range 0 to NA - 1 := 0;            -- A beat counter in PA
    signal bcnt    : natural range 0 to IB - 1 := 0;            -- B block beat counter
    signal rcnt    : natural range 0 to IA - 1 := 0;            -- A block read counter
    signal blk   : natural range 0 to OUTER - 1 := 0;         -- current B block
    signal wa    : natural range 0 to NR - 1 := 0;            -- RAM write pointer
    signal rp    : natural range 0 to NR - 1 := 0;            -- RAM read pointer
    signal nrp, raddr : natural range 0 to NR - 1;
    signal ov    : std_logic := '0';
    signal can, pass, store, adv, rdy : std_logic;
begin
    can   <= (not ov) or out_ready;
    store <= '1' when state = PA and acnt >= IA else '0';                       -- A beat goes to the RAM
    pass  <= '1' when (state = PA and acnt < IA) or state = PB else '0';        -- beat goes to the output
    rdy   <= store or (pass and can);
    adv   <= '1' when state = RDA and can = '1' else '0';                      -- RAM value goes to the output
    in_ready  <= rdy;
    out_valid <= ov;

    nrp <= 0 when rp = NR - 1 else rp + 1;
    raddr  <= nrp when adv = '1' else rp;

    -- buffer of A blocks 1..OUTER-1: inferred RAM, one write port, registered read
    process (clk)
    begin
        if rising_edge(clk) then
            if store = '1' and in_valid = '1' then
                ram(wa) <= in_data;
            end if;
            rd <= ram(raddr);
        end if;
    end process;

    process (clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state <= PA; acnt <= 0; bcnt <= 0; rcnt <= 0; blk <= 0; wa <= 0; rp <= 0; ov <= '0';
            else
                if out_ready = '1' then
                    ov <= '0';
                end if;
                if pass = '1' and can = '1' and in_valid = '1' then
                    out_data <= in_data; ov <= '1';
                elsif adv = '1' then
                    out_data <= rd; ov <= '1';
                end if;
                case state is
                    when PA =>
                        if rdy = '1' and in_valid = '1' then
                            if store = '1' then
                                if wa = NR - 1 then wa <= 0; else wa <= wa + 1; end if;
                            end if;
                            if acnt = NA - 1 then
                                acnt <= 0; state <= PB;
                            else
                                acnt <= acnt + 1;
                            end if;
                        end if;
                    when PB =>
                        if rdy = '1' and in_valid = '1' then
                            if bcnt = IB - 1 then
                                bcnt <= 0;
                                if blk = OUTER - 1 then
                                    blk <= 0; state <= PA;
                                else
                                    blk <= blk + 1; state <= RDA;
                                end if;
                            else
                                bcnt <= bcnt + 1;
                            end if;
                        end if;
                    when RDA =>
                        if adv = '1' then
                            rp <= nrp;
                            if rcnt = IA - 1 then
                                rcnt <= 0; state <= PB;
                            else
                                rcnt <= rcnt + 1;
                            end if;
                        end if;
                end case;
            end if;
        end if;
    end process;
end architecture;
