-- TFLM int8 MEAN over the spatial axes (global average pooling). Golden: golden/tfb/tflm.py mean_s8.
--   in : H*W*C int8 (NHWC), out: C int8
--   sum[ch] = sum over positions of x; out[ch] = clamp(mbqm32(sum[ch] - IN_ZP*H*W, MULT, SHIFT) + OUT_ZP, -128, 127)
--   with MULT/SHIFT already adjusted for the element count (tflm.mean_params) and
--   mbqm32(v, m, s) = div_pow2(srdhm(v << max(s,0), m), max(-s,0)) (TFLM int32 MultiplyByQuantizedMultiplier).
-- Channel sums live in an inferred RAM of C int32 words. 2 cycles per input beat, 2 per output (+ handshake).
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.tfb_pkg.all;

entity tfb_mean is
    generic (H, W, C : positive := 1; IN_ZP, OUT_ZP : integer := 0; MULT : integer := 1073741824;
             SHIFT : integer := 0);
    port (
        clk, rst  : in  std_logic;
        in_valid  : in  std_logic;
        in_ready  : out std_logic;
        in_data   : in  std_logic_vector(7 downto 0);
        out_valid : out std_logic;
        out_ready : in  std_logic;
        out_data  : out std_logic_vector(7 downto 0));
end entity;

architecture rtl of tfb_mean is
    constant NP  : positive := H * W;
    constant M32 : signed(31 downto 0) := to_signed(MULT, 32);

    type ram_t is array (0 to C - 1) of signed(31 downto 0);
    signal ram   : ram_t;
    signal rd    : signed(31 downto 0);
    signal ch     : natural range 0 to C - 1 := 0;
    signal pos     : natural range 0 to NP - 1 := 0;
    signal x     : signed(7 downto 0);
    signal wd    : signed(31 downto 0);
    type state_t is (ACC_IN, ACC_WR, OUT_WAIT, OUT_EMIT);
    signal state : state_t := ACC_IN;
    signal ov    : std_logic := '0';
begin
    in_ready  <= '1' when state = ACC_IN else '0';
    out_valid <= ov;
    wd        <= resize(x, 32) when pos = 0 else rd + resize(x, 32);

    -- sums RAM: write in ACC_WR (address ch), registered read of address ch
    process (clk)
    begin
        if rising_edge(clk) then
            if state = ACC_WR then
                ram(ch) <= wd;
            end if;
            rd <= ram(ch);
        end if;
    end process;

    process (clk)
        variable v, q : signed(31 downto 0);
        variable y    : signed(32 downto 0);
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state <= ACC_IN; ch <= 0; pos <= 0; ov <= '0';
            else
                case state is
                    when ACC_IN =>                        -- rd <= sum[ch] at the capturing edge
                        if in_valid = '1' then
                            x <= signed(in_data); state <= ACC_WR;
                        end if;
                    when ACC_WR =>                        -- sum[ch] <= wd (this edge); next channel
                        if ch = C - 1 then
                            ch <= 0;
                            if pos = NP - 1 then
                                pos <= 0; state <= OUT_WAIT;
                            else
                                pos <= pos + 1; state <= ACC_IN;
                            end if;
                        else
                            ch <= ch + 1; state <= ACC_IN;
                        end if;
                    when OUT_WAIT =>                      -- registered read of sum[ch]
                        state <= OUT_EMIT;
                    when OUT_EMIT =>
                        if ov = '0' then
                            v := rd - to_signed(IN_ZP * NP, 32);              -- int32 wrap
                            if SHIFT > 0 then
                                q := srdhm(shift_left(v, SHIFT), M32);
                            else
                                q := div_pow2(srdhm(v, M32), -SHIFT);
                            end if;
                            y := resize(q, 33) + OUT_ZP;
                            if y < -128 then
                                y := to_signed(-128, 33);
                            elsif y > 127 then
                                y := to_signed(127, 33);
                            end if;
                            out_data <= std_logic_vector(y(7 downto 0));
                            ov <= '1';
                        elsif out_ready = '1' then
                            ov <= '0';
                            if ch = C - 1 then
                                ch <= 0; state <= ACC_IN;
                            else
                                ch <= ch + 1; state <= OUT_WAIT;
                            end if;
                        end if;
                end case;
            end if;
        end if;
    end process;
end architecture;
