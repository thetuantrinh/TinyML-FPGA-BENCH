-- CMSIS-NN compatible int8 2-D pooling. MODE 0 = arm_max_pool_s8, MODE 1 = arm_avgpool_s8.
-- Golden: golden/tfb/cmsis.py max_pool_s8 / avgpool_s8.
--   in : H*W*C int8 values (NHWC order, one per beat) form one frame; buffered in an inferred RAM
--   out: OH*OW*C int8 values (NHWC order, one per beat)
--   window of output (oy, ox): rows oy*SY-PY .. +KH-1, cols ox*SX-PX .. +KW-1, clipped to the valid input
--   (padding taps are ignored; count = number of valid taps).
--   max: y = clamp(max over valid taps, ACT_MIN, ACT_MAX); a window with count 0 gives -128 (not clamped)
--   avg: s = sum over valid taps; s' = s + count/2 if s > 0 else s - count/2; q = s'/count truncated toward
--        zero (sequential restoring divider on |s'|, sign fixed afterwards); y = clamp(q, ACT_MIN, ACT_MAX);
--        a window with count 0 gives 0 (not clamped)
-- Cycles per frame: H*W*C load beats + OH*OW*C*(KH*KW + 2) for max, OH*OW*C*(KH*KW + 2 + DB) for avg
-- (DB = clog2(KH*KW) + 8 divider steps), plus output handshake stalls.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.tfb_pkg.all;

entity tfb_pool2d is
    generic (
        MODE               : natural  := 0;
        H, W, C            : positive := 1;
        KH, KW             : positive := 1;
        SY, SX             : positive := 1;
        PY, PX             : natural  := 0;
        OH, OW             : positive := 1;
        ACT_MIN            : integer  := -128;
        ACT_MAX            : integer  := 127);
    port (
        clk, rst  : in  std_logic;
        in_valid  : in  std_logic;
        in_ready  : out std_logic;
        in_data   : in  std_logic_vector(7 downto 0);
        out_valid : out std_logic;
        out_ready : in  std_logic;
        out_data  : out std_logic_vector(7 downto 0));
end entity;

architecture rtl of tfb_pool2d is
    constant NX : positive := H * W * C;
    constant NT : positive := KH * KW;                 -- taps per window
    constant CB : positive := clog2(NT + 1);           -- count bits
    constant DB : positive := clog2(NT) + 8;           -- |s'| <= 128*NT + NT/2 < 2^DB
    constant SW : positive := DB + 1;                  -- signed sum width

    type xram_t is array (0 to NX - 1) of signed(7 downto 0);
    signal xram : xram_t;
    type state_t is (LOAD, WIN, DIV, EMIT);
    signal state : state_t := LOAD;
    signal ld    : natural range 0 to NX - 1 := 0;
    signal oy    : natural range 0 to OH - 1 := 0;
    signal ox    : natural range 0 to OW - 1 := 0;
    signal ch    : natural range 0 to C - 1 := 0;
    signal ky    : natural range 0 to KH - 1 := 0;
    signal kx    : natural range 0 to KW - 1 := 0;
    signal issuing : std_logic := '0';
    signal s1_v, s1_in, s1_first, s1_last : std_logic := '0';
    signal x_r   : signed(7 downto 0);
    signal acc   : signed(SW - 1 downto 0);
    signal cnt   : unsigned(CB - 1 downto 0);
    -- divider
    signal dq    : unsigned(DB - 1 downto 0);            -- dividend, shifted out MSB first; quotient shifted in
    signal rm    : unsigned(CB - 1 downto 0);            -- partial remainder (< cnt)
    signal neg   : std_logic := '0';
    signal dstep : natural range 0 to DB - 1 := 0;
    signal ov    : std_logic := '0';
    -- input buffer ports
    signal xa    : natural range 0 to NX - 1;
    signal xin   : std_logic;
    signal xwe   : std_logic;

    function clamp8(v : signed; lo, hi : integer) return std_logic_vector is
        variable y : signed(v'length - 1 downto 0) := v;
    begin
        if y < lo then
            y := to_signed(lo, y'length);
        elsif y > hi then
            y := to_signed(hi, y'length);
        end if;
        return std_logic_vector(y(7 downto 0));
    end function;
begin
    -- tap address of the current counters (combinational)
    process (all)
        variable iy, ix : integer;
    begin
        iy := oy * SY - PY + ky;
        ix := ox * SX - PX + kx;
        if iy >= 0 and iy < H and ix >= 0 and ix < W then
            xa <= (iy * W + ix) * C + ch; xin <= '1';
        else
            xa <= 0; xin <= '0';
        end if;
    end process;

    -- input buffer: inferred RAM, one write port (LOAD) and one registered read
    xwe <= '1' when state = LOAD and in_valid = '1' else '0';
    process (clk)
    begin
        if rising_edge(clk) then
            if xwe = '1' then
                xram(ld) <= signed(in_data);
            end if;
            x_r <= xram(xa);
        end if;
    end process;

    in_ready  <= '1' when state = LOAD else '0';
    out_valid <= ov;

    process (clk)
        variable a     : signed(SW - 1 downto 0);
        variable n     : unsigned(CB - 1 downto 0);
        variable sp    : signed(SW - 1 downto 0);
        variable t     : unsigned(CB downto 0);
        variable qb    : std_logic;
        variable q     : unsigned(DB - 1 downto 0);
        variable qs    : signed(SW - 1 downto 0);
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state <= LOAD; ld <= 0; issuing <= '0'; s1_v <= '0'; ov <= '0';
                oy <= 0; ox <= 0; ch <= 0; ky <= 0; kx <= 0; dstep <= 0;
            else
                -- stage 0 -> 1: registered RAM read and tap flags
                s1_in    <= xin;
                s1_v     <= issuing;
                if ky = 0 and kx = 0 then s1_first <= '1'; else s1_first <= '0'; end if;
                if ky = KH - 1 and kx = KW - 1 then s1_last <= '1'; else s1_last <= '0'; end if;

                case state is
                    when LOAD =>
                        if in_valid = '1' then
                            if ld = NX - 1 then
                                ld <= 0; issuing <= '1'; state <= WIN;
                            else
                                ld <= ld + 1;
                            end if;
                        end if;

                    when WIN =>
                        if issuing = '1' then                -- advance the window counters
                            if kx = KW - 1 then
                                kx <= 0;
                                if ky = KH - 1 then
                                    ky <= 0; issuing <= '0';
                                else
                                    ky <= ky + 1;
                                end if;
                            else
                                kx <= kx + 1;
                            end if;
                        end if;
                        if s1_v = '1' then                   -- stage 2: accumulate max or sum, count taps
                            if s1_first = '1' then
                                n := (others => '0');
                                if MODE = 0 then a := to_signed(-128, SW); else a := (others => '0'); end if;
                            else
                                n := cnt; a := acc;
                            end if;
                            if s1_in = '1' then
                                n := n + 1;
                                if MODE = 0 then
                                    if resize(x_r, SW) > a then a := resize(x_r, SW); end if;
                                else
                                    a := a + resize(x_r, SW);
                                end if;
                            end if;
                            acc <= a; cnt <= n;
                            if s1_last = '1' then
                                if n = 0 then                -- empty window
                                    if MODE = 0 then out_data <= x"80"; else out_data <= x"00"; end if;
                                    ov <= '1'; state <= EMIT;
                                elsif MODE = 0 then
                                    out_data <= clamp8(a, ACT_MIN, ACT_MAX);
                                    ov <= '1'; state <= EMIT;
                                else                         -- round half away from zero, then divide
                                    if a > 0 then
                                        sp := a + signed(resize(shift_right(n, 1), SW));
                                    else
                                        sp := a - signed(resize(shift_right(n, 1), SW));
                                    end if;
                                    neg <= sp(SW - 1);
                                    sp  := abs(sp);
                                    dq  <= unsigned(sp(DB - 1 downto 0));
                                    rm  <= (others => '0');
                                    dstep <= 0; state <= DIV;
                                end if;
                            end if;
                        end if;

                    when DIV =>                              -- restoring division |s'| / cnt, one bit per cycle
                        t := rm & dq(DB - 1);
                        if t >= resize(cnt, CB + 1) then
                            t := t - resize(cnt, CB + 1); qb := '1';
                        else
                            qb := '0';
                        end if;
                        rm <= t(CB - 1 downto 0);
                        q  := dq(DB - 2 downto 0) & qb;
                        dq <= q;
                        if dstep = DB - 1 then
                            if neg = '1' then
                                qs := -signed(resize(q, SW));
                            else
                                qs := signed(resize(q, SW));
                            end if;
                            out_data <= clamp8(qs, ACT_MIN, ACT_MAX);
                            ov <= '1'; state <= EMIT;
                        else
                            dstep <= dstep + 1;
                        end if;

                    when EMIT =>
                        if out_ready = '1' then
                            ov <= '0';
                            if ch = C - 1 then
                                ch <= 0;
                                if ox = OW - 1 then
                                    ox <= 0;
                                    if oy = OH - 1 then
                                        oy <= 0; state <= LOAD;
                                    else
                                        oy <= oy + 1; issuing <= '1'; state <= WIN;
                                    end if;
                                else
                                    ox <= ox + 1; issuing <= '1'; state <= WIN;
                                end if;
                            else
                                ch <= ch + 1; issuing <= '1'; state <= WIN;
                            end if;
                        end if;
                end case;
            end if;
        end if;
    end process;
end architecture;
