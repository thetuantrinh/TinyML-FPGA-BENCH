-- Layer of H leaky integrate-and-fire neurons, frames of W steps. Golden: golden/tfb/spiking.py lif_layer
--   in : one step, H signed currents of I_BITS packed (neuron j in bits I_BITS*(j+1)-1 .. I_BITS*j)
--   out: H spike bits.   V = V - (V >>> K) + I ; s = V >= TH ; V -= TH where s.  V = 0 at frame start.
-- All neurons update in parallel (H adders, H comparators, no multiplier).
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity tfb_lif_layer is
    generic (H : positive := 8; W : positive := 64; K : positive := 3; TH : positive := 20;
             I_BITS : positive := 10; V_BITS : positive := 16);
    port (
        clk, rst  : in  std_logic;
        in_valid  : in  std_logic;
        in_ready  : out std_logic;
        in_data   : in  std_logic_vector(H * I_BITS - 1 downto 0);
        out_valid : out std_logic;
        out_ready : in  std_logic;
        out_data  : out std_logic_vector(H - 1 downto 0));
end entity;

architecture rtl of tfb_lif_layer is
    type v_t is array (0 to H - 1) of signed(V_BITS - 1 downto 0);
    signal V  : v_t := (others => (others => '0'));
    signal t  : natural range 0 to W - 1 := 0;
    signal ov : std_logic := '0';
begin
    in_ready  <= (not ov) or out_ready;
    out_valid <= ov;

    process (clk)
        variable vo, vn : signed(V_BITS - 1 downto 0);
        variable s      : std_logic_vector(H - 1 downto 0);
    begin
        if rising_edge(clk) then
            if rst = '1' then
                ov <= '0'; t <= 0; V <= (others => (others => '0'));
            elsif in_valid = '1' and ((not ov) or out_ready) = '1' then
                for j in 0 to H - 1 loop
                    if t = 0 then vo := (others => '0'); else vo := V(j); end if;
                    vn := vo - shift_right(vo, K) + resize(signed(in_data(I_BITS * (j + 1) - 1 downto I_BITS * j)), V_BITS);
                    if vn >= TH then
                        s(j) := '1';
                        vn   := vn - TH;
                    else
                        s(j) := '0';
                    end if;
                    V(j) <= vn;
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
