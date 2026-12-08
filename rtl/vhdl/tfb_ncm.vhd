-- On-device learning: EMA prototype classifier (nearest class mean without multiplier or divider).
-- Golden: golden/tfb/learning.py EmaPrototypeClassifier
--   in : op (1 = learn, 0 = infer), label, D int8 features packed (feature i in bits 8i+7 .. 8i)
--   out: class (learn: the label) and L1 distance (learn: 0; no learned class: all ones)
-- Learn:  P[cls] = x << F on the first sample, else P[cls] += ((x << F) - P[cls]) >>> K
-- Infer:  argmin over learned classes of sum_i |(x_i << F) - P[cls][i]|, lowest index on ties.
-- Prototypes live in one inferred RAM of C*D words (P_BITS); 2 cycles per element.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.tfb_pkg.all;

entity tfb_ncm is
    generic (C : positive := 4; D : positive := 16; K : natural := 3; F : natural := 4;
             P_BITS : positive := 16; D_BITS : positive := 24);
    port (
        clk, rst  : in  std_logic;
        in_valid  : in  std_logic;
        in_ready  : out std_logic;
        in_op     : in  std_logic;
        in_label  : in  unsigned(clog2(C) - 1 downto 0);
        in_data   : in  std_logic_vector(8 * D - 1 downto 0);
        out_valid : out std_logic;
        out_ready : in  std_logic;
        out_class : out unsigned(clog2(C) - 1 downto 0);
        out_dist  : out unsigned(D_BITS - 1 downto 0));
end entity;

architecture rtl of tfb_ncm is
    type ram_t is array (0 to C * D - 1) of signed(P_BITS - 1 downto 0);
    signal ram   : ram_t;
    signal rd    : signed(P_BITS - 1 downto 0);
    signal addr  : natural range 0 to C * D - 1 := 0;
    signal we    : std_logic := '0';
    signal waddr : natural range 0 to C * D - 1 := 0;
    signal wd    : signed(P_BITS - 1 downto 0);

    type state_t is (IDLE, LEARN_RD, LEARN_WR, INFER_RD, INFER_ACC, EMIT);
    signal state : state_t := IDLE;
    type xarr_t is array (0 to D - 1) of signed(7 downto 0);
    signal x     : xarr_t;
    signal cls     : natural range 0 to C - 1 := 0;
    signal i     : natural range 0 to D - 1 := 0;
    signal valid : std_logic_vector(C - 1 downto 0) := (others => '0');
    signal dacc  : unsigned(D_BITS - 1 downto 0);
    signal best  : natural range 0 to C - 1 := 0;
    signal bd    : unsigned(D_BITS - 1 downto 0);
    signal ov    : std_logic := '0';

    function xf(v : signed(7 downto 0)) return signed is
    begin
        return shift_left(resize(v, P_BITS), F);
    end function;
begin
    in_ready  <= '1' when state = IDLE else '0';
    out_valid <= ov;

    -- single-port RAM, registered read (infers block RAM)
    process (clk)
    begin
        if rising_edge(clk) then
            if we = '1' then
                ram(waddr) <= wd;
            end if;
            rd <= ram(addr);
        end if;
    end process;

    process (clk)
        variable diff : signed(P_BITS downto 0);
        variable tot  : unsigned(D_BITS - 1 downto 0);
    begin
        if rising_edge(clk) then
            we <= '0';
            if rst = '1' then
                state <= IDLE; ov <= '0'; valid <= (others => '0');
            else
                case state is
                    when IDLE =>
                        if in_valid = '1' then
                            for n in 0 to D - 1 loop
                                x(n) <= signed(in_data(8 * n + 7 downto 8 * n));
                            end loop;
                            i <= 0;
                            if in_op = '1' then
                                cls <= to_integer(in_label); addr <= to_integer(in_label) * D;
                                state <= LEARN_RD;
                            else
                                cls <= 0; addr <= 0; dacc <= (others => '0');
                                best <= 0; bd <= (others => '1');
                                state <= INFER_RD;
                            end if;
                        end if;

                    when LEARN_RD =>                      -- rd becomes valid next cycle
                        state <= LEARN_WR;

                    when LEARN_WR =>
                        if valid(cls) = '0' then
                            wd <= xf(x(i));
                        else
                            wd <= rd + shift_right(xf(x(i)) - rd, K);
                        end if;
                        we <= '1'; waddr <= addr;
                        if i = D - 1 then
                            valid(cls)  <= '1';
                            out_class <= to_unsigned(cls, out_class'length);
                            out_dist  <= (others => '0');
                            ov <= '1'; state <= EMIT;
                        else
                            i <= i + 1; addr <= addr + 1; state <= LEARN_RD;
                        end if;
                    when INFER_RD =>
                        if valid(cls) = '0' then             -- skip unlearned classes
                            if cls = C - 1 then
                                out_class <= to_unsigned(best, out_class'length);
                                out_dist <= bd; ov <= '1'; state <= EMIT;
                            else
                                cls <= cls + 1; addr <= (cls + 1) * D; i <= 0;
                            end if;
                        else
                            state <= INFER_ACC;
                        end if;

                    when INFER_ACC =>
                        diff := resize(xf(x(i)), P_BITS + 1) - resize(rd, P_BITS + 1);
                        if diff < 0 then
                            diff := -diff;
                        end if;
                        tot  := dacc + resize(unsigned(diff), D_BITS);
                        if i = D - 1 then
                            dacc <= (others => '0');
                            if tot < bd then
                                bd <= tot; best <= cls;
                            end if;
                            if cls = C - 1 then
                                if tot < bd then
                                    out_class <= to_unsigned(cls, out_class'length);
                                    out_dist  <= tot;
                                else
                                    out_class <= to_unsigned(best, out_class'length);
                                    out_dist  <= bd;
                                end if;
                                ov <= '1'; state <= EMIT;
                            else
                                cls <= cls + 1; addr <= (cls + 1) * D; i <= 0; state <= INFER_RD;
                            end if;
                        else
                            dacc <= tot; i <= i + 1; addr <= addr + 1; state <= INFER_RD;
                        end if;

                    when EMIT =>
                        if out_ready = '1' then
                            ov <= '0'; state <= IDLE;
                        end if;
                end case;
            end if;
        end if;
    end process;
end architecture;
