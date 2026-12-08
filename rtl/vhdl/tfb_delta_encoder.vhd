-- Delta (send-on-delta) spike encoder, frames of W steps. Golden: golden/tfb/spiking.py delta_encoder
--   in : one step, NC int8 channels packed (channel c in bits 8c+7 .. 8c)
--   out: 2*NC spike bits (bit 2c = up, bit 2c+1 = down)
-- The reference is set to the first sample of every frame.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity tfb_delta_encoder is
    generic (NC : positive := 3; W : positive := 64; TH : positive := 8);
    port (
        clk, rst  : in  std_logic;
        in_valid  : in  std_logic;
        in_ready  : out std_logic;
        in_data   : in  std_logic_vector(8 * NC - 1 downto 0);
        out_valid : out std_logic;
        out_ready : in  std_logic;
        out_data  : out std_logic_vector(2 * NC - 1 downto 0));
end entity;

architecture rtl of tfb_delta_encoder is
    type ref_t is array (0 to NC - 1) of signed(9 downto 0);   -- ref stays within [-127-TH, 127+TH]
    signal ref : ref_t;
    signal t   : natural range 0 to W - 1 := 0;
    signal ov  : std_logic := '0';
begin
    in_ready  <= (not ov) or out_ready;
    out_valid <= ov;

    process (clk)
        variable x, d : signed(10 downto 0);
        variable s    : std_logic_vector(2 * NC - 1 downto 0);
    begin
        if rising_edge(clk) then
            if rst = '1' then
                ov <= '0'; t <= 0;
            elsif in_valid = '1' and ((not ov) or out_ready) = '1' then
                for c in 0 to NC - 1 loop
                    x := resize(signed(in_data(8 * c + 7 downto 8 * c)), 11);
                    if t = 0 then
                        ref(c) <= resize(x, 10);
                        s(2 * c) := '0'; s(2 * c + 1) := '0';
                    else
                        d := x - resize(ref(c), 11);
                        if d >= TH then s(2 * c) := '1'; else s(2 * c) := '0'; end if;
                        if d <= -TH then s(2 * c + 1) := '1'; else s(2 * c + 1) := '0'; end if;
                        if d >= TH then
                            ref(c) <= ref(c) + TH;
                        elsif d <= -TH then
                            ref(c) <= ref(c) - TH;
                        end if;
                    end if;
                end loop;
                out_data <= s;
                ov       <= '1';
                if t = W - 1 then t <= 0; else t <= t + 1; end if;
            elsif out_ready = '1' then
                ov <= '0';
            end if;
        end if;
    end process;
end architecture;
