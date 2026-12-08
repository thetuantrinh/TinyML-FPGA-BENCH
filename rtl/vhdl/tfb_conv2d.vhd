-- CMSIS-NN compatible int8 convolution engine, one MAC per cycle.
-- Golden: golden/tfb/cmsis.py conv_s8 (arm_convolve_wrapper_s8). One engine covers:
--   conv2d, conv1d (H = KH = 1), 1x1 / 1xN conv, grouped conv (GROUPS), depthwise conv (GROUPS = CI, CO = CI*ch_mult,
--   weights re-laid out as [CO][KH][KW][1]) and fully connected (H = W = KH = KW = 1, CI = K, FILT_OFF).
--   in : H*W*CI int8 values (NHWC order, one per beat) form one frame (batch item)
--   out: OH*OW*CO int8 values (NHWC order, one per beat)
--   acc = bias[oc] + sum_{ky,kx,c} (x[iy][ix][g*CG+c] + IN_OFF) * (w[oc][ky][kx][c] + FILT_OFF), padding taps skipped
--   y   = clamp(cmsis_requant(acc, mult[oc], shift[oc]) + OUT_OFF, ACT_MIN, ACT_MAX)
-- ROM files (hex, one two's-complement word per line): W_FILE CO*KH*KW*CG bytes in [oc][ky][kx][c] order,
-- B_FILE CO int32, M_FILE CO int32 multipliers, S_FILE CO shifts (int32, -31..30). Per-tensor: repeat the value.
-- Cycles per frame: H*W*CI load beats + OH*OW*CO*(KH*KW*CG + 5) + output handshakes (2 requantisation stages).
-- LINEBUF = 0: the whole input frame is buffered (H*W*CI bytes).
-- LINEBUF = 1: only R = min((KH-1)*DY+1, H) input rows are kept in a circular row buffer (R*W*CI bytes). Rows are
--   loaded on demand: before output row oy, input rows up to oy*SY-PY+(KH-1)*DY are read; rows that no output needs
--   are drained at the end of the frame. Same arithmetic and output order; load and compute alternate per row.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.tfb_pkg.all;

entity tfb_conv2d is
    generic (
        H, W, CI, CO       : positive := 1;
        KH, KW             : positive := 1;
        SY, SX             : positive := 1;
        PY, PX             : natural  := 0;
        DY, DX             : positive := 1;
        GROUPS             : positive := 1;
        OH, OW             : positive := 1;
        IN_OFF, FILT_OFF   : integer  := 0;
        OUT_OFF            : integer  := 0;
        ACT_MIN            : integer  := -128;
        ACT_MAX            : integer  := 127;
        LINEBUF            : natural  := 0;
        W_FILE             : string   := "weights.mem";
        B_FILE             : string   := "bias.mem";
        M_FILE             : string   := "mult.mem";
        S_FILE             : string   := "shift.mem";
        W_INIT, B_INIT, M_INIT, S_INIT : integer_vector := NO_INIT);  -- optional ROM data (see tfb_pkg.rom_vals)
    port (
        clk, rst  : in  std_logic;
        in_valid  : in  std_logic;
        in_ready  : out std_logic;
        in_data   : in  std_logic_vector(7 downto 0);
        out_valid : out std_logic;
        out_ready : in  std_logic;
        out_data  : out std_logic_vector(7 downto 0));
end entity;

architecture rtl of tfb_conv2d is
    constant CG   : positive := CI / GROUPS;          -- input channels per group
    constant CPG  : positive := CO / GROUPS;          -- output channels per group
    constant NX   : positive := H * W * CI;
    constant NT   : positive := KH * KW * CG;         -- taps per output
    constant NWT  : positive := CO * NT;
    constant KHE  : positive := (KH - 1) * DY + 1;    -- effective kernel height
    function rows_buffered return positive is
    begin
        if LINEBUF = 0 or KHE >= H then return H; else return KHE; end if;
    end function;
    constant R    : positive := rows_buffered;        -- buffered input rows
    constant RW   : positive := W * CI;               -- bytes per input row
    constant NXB  : positive := R * RW;
    -- input rows that must have arrived before output row o can be computed
    function need(o : natural) return natural is
        variable hi : integer;
    begin
        if LINEBUF = 0 then return H; end if;
        hi := o * SY - PY + KHE - 1;
        if hi >= H - 1 then return H; elsif hi < 0 then return 0; else return hi + 1; end if;
    end function;

    type wrom_t is array (0 to NWT - 1) of signed(7 downto 0);
    type i32rom_t is array (0 to CO - 1) of signed(31 downto 0);
    type xram_t is array (0 to NXB - 1) of signed(7 downto 0);

    impure function init_w return wrom_t is
        constant v : integer_vector := rom_vals(W_INIT, W_FILE, NWT, 8);
        variable r : wrom_t;
    begin
        for k in r'range loop r(k) := to_signed(v(k), 8); end loop;
        return r;
    end function;
    impure function init_32(init : integer_vector; f : string) return i32rom_t is
        constant v : integer_vector := rom_vals(init, f, CO, 32);
        variable r : i32rom_t;
    begin
        for k in r'range loop r(k) := to_signed(v(k), 32); end loop;
        return r;
    end function;

    constant WROM : wrom_t   := init_w;
    constant BROM : i32rom_t := init_32(B_INIT, B_FILE);
    constant MROM : i32rom_t := init_32(M_INIT, M_FILE);
    constant SROM : i32rom_t := init_32(S_INIT, S_FILE);

    signal xram : xram_t;
    type state_t is (LOAD, MAC, RQ1, RQ2, EMIT);    -- RQ1/RQ2: pipelined requantisation
    signal state : state_t := LOAD;
    signal ld    : natural range 0 to RW - 1 := 0;    -- byte within the current input row
    signal nr    : natural range 0 to H := 0;         -- input rows received in this frame
    signal slot  : natural range 0 to R - 1 := 0;     -- row-buffer slot of the next input row
    signal drain : std_logic := '0';                  -- all outputs done, consuming unused rows
    -- output position and tap counters
    signal oy    : natural range 0 to OH - 1 := 0;
    signal ox    : natural range 0 to OW - 1 := 0;
    signal oc    : natural range 0 to CO - 1 := 0;
    signal ky    : natural range 0 to KH - 1 := 0;
    signal kx    : natural range 0 to KW - 1 := 0;
    signal c     : natural range 0 to CG - 1 := 0;
    signal wa    : natural range 0 to NWT - 1 := 0;   -- weight address = oc*NT + tap
    signal issuing : std_logic := '0';
    -- stage 1
    signal s1_v, s1_in, s1_first, s1_last : std_logic := '0';
    signal x_r, w_r : signed(7 downto 0);
    signal acc   : signed(31 downto 0);
    signal prod  : signed(63 downto 0);
    signal ov    : std_logic := '0';
    -- input buffer ports (inferred single-port RAM: one write port in LOAD, one registered read)
    signal xa    : natural range 0 to NXB - 1;
    signal xwa   : natural range 0 to NXB - 1;
    signal xin   : std_logic;
    signal xwe   : std_logic;
begin
    -- tap address of the current counters (combinational)
    process (all)
        variable iy, ix, row : integer;
    begin
        iy := oy * SY - PY + ky * DY;
        ix := ox * SX - PX + kx * DX;
        if LINEBUF = 0 then row := iy; else row := iy mod R; end if;
        if iy >= 0 and iy < H and ix >= 0 and ix < W then
            xa <= (row * W + ix) * CI + (oc / CPG) * CG + c; xin <= '1';
        else
            xa <= 0; xin <= '0';
        end if;
    end process;

    xwe <= '1' when state = LOAD and in_valid = '1' else '0';
    xwa <= slot * RW + ld;
    process (clk)
    begin
        if rising_edge(clk) then
            if xwe = '1' then
                xram(xwa) <= signed(in_data);
            end if;
            x_r <= xram(xa);
        end if;
    end process;

    in_ready  <= '1' when state = LOAD else '0';
    out_valid <= ov;

    process (clk)
        variable a, p   : signed(31 downto 0);
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state <= LOAD; ld <= 0; nr <= 0; slot <= 0; drain <= '0'; issuing <= '0'; s1_v <= '0'; ov <= '0';
                oy <= 0; ox <= 0; oc <= 0; ky <= 0; kx <= 0; c <= 0; wa <= 0;
            else
                -- stage 0 -> 1: address generation and registered memory reads
                s1_in    <= xin;
                w_r      <= WROM(wa);
                s1_v     <= issuing;
                if ky = 0 and kx = 0 and c = 0 then s1_first <= '1'; else s1_first <= '0'; end if;
                if ky = KH - 1 and kx = KW - 1 and c = CG - 1 then s1_last <= '1'; else s1_last <= '0'; end if;

                case state is
                    when LOAD =>
                        if in_valid = '1' then
                            if ld = RW - 1 then                  -- an input row is complete
                                ld <= 0;
                                if slot = R - 1 then slot <= 0; else slot <= slot + 1; end if;
                                if drain = '1' then
                                    if nr + 1 = H then           -- frame consumed: start the next one
                                        nr <= 0; slot <= 0; drain <= '0';
                                    else
                                        nr <= nr + 1;
                                    end if;
                                elsif nr + 1 >= need(oy) then
                                    nr <= nr + 1; issuing <= '1'; state <= MAC;
                                else
                                    nr <= nr + 1;
                                end if;
                            else
                                ld <= ld + 1;
                            end if;
                        end if;

                    when MAC =>
                        if issuing = '1' then                -- advance the tap counters
                            if wa /= NWT - 1 then
                                wa <= wa + 1;
                            end if;
                            if c = CG - 1 then
                                c <= 0;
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
                            else
                                c <= c + 1;
                            end if;
                        end if;
                        if s1_v = '1' then                   -- stage 2: accumulate
                            if s1_in = '1' then
                                p := resize((resize(x_r, 10) + IN_OFF) * (resize(w_r, 10) + FILT_OFF), 32);
                            else
                                p := (others => '0');
                            end if;
                            if s1_first = '1' then
                                a := BROM(oc) + p;
                            else
                                a := acc + p;
                            end if;
                            acc <= a;
                            if s1_last = '1' then
                                state <= RQ1;
                            end if;
                        end if;

                    when RQ1 =>                                  -- (acc << shift) * multiplier
                        prod  <= rq_mul(acc, MROM(oc), to_integer(SROM(oc)));
                        state <= RQ2;

                    when RQ2 =>                                  -- round, shift, offset, clamp
                        out_data <= std_logic_vector(rq_fin(prod, to_integer(SROM(oc)), OUT_OFF, ACT_MIN, ACT_MAX));
                        ov <= '1'; state <= EMIT;

                    when EMIT =>
                        if out_ready = '1' then
                            ov <= '0';
                            if oc = CO - 1 then
                                oc <= 0; wa <= 0;
                                if ox = OW - 1 then
                                    ox <= 0;
                                    if oy = OH - 1 then
                                        oy <= 0; state <= LOAD;
                                        if nr = H then           -- every row was read: next frame
                                            nr <= 0; slot <= 0;
                                        else                     -- skip the rows no output needs
                                            drain <= '1';
                                        end if;
                                    elsif nr >= need(oy + 1) then
                                        oy <= oy + 1; issuing <= '1'; state <= MAC;
                                    else
                                        oy <= oy + 1; state <= LOAD;
                                    end if;
                                else
                                    ox <= ox + 1; issuing <= '1'; state <= MAC;
                                end if;
                            else
                                oc <= oc + 1; issuing <= '1'; state <= MAC;
                            end if;
                        end if;
                end case;
            end if;
        end if;
    end process;
end architecture;
