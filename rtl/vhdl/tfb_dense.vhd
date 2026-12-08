-- Fully connected int8 layer, one MAC per cycle. Golden: golden/tfb/dense.py
--   in : N_IN int8 values (one per beat) form one input vector
--   out: N_OUT int8 values (one per beat), y[o] = requant(b[o] + sum_i x[i] * W[o][i])
-- Weights: W_FILE, N_OUT*N_IN bytes, row-major (o, i). Bias: B_FILE, N_OUT int32 words.
-- Latency per vector: N_IN load beats + N_OUT * (N_IN + 2) cycles + output handshakes.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.tfb_pkg.all;

entity tfb_dense is
    generic (
        N_IN   : positive := 16;
        N_OUT  : positive := 8;
        M      : integer  := 1;
        S      : natural  := 0;
        ZP     : integer  := 0;
        LO     : integer  := -128;
        HI     : integer  := 127;
        W_FILE : string   := "weights.mem";
        B_FILE : string   := "bias.mem";
        W_INIT, B_INIT : integer_vector := NO_INIT);  -- optional ROM data (see tfb_pkg.rom_vals)
    port (
        clk, rst  : in  std_logic;
        in_valid  : in  std_logic;
        in_ready  : out std_logic;
        in_data   : in  signed(7 downto 0);
        out_valid : out std_logic;
        out_ready : in  std_logic;
        out_data  : out signed(7 downto 0));
end entity;

architecture rtl of tfb_dense is
    type wrom_t is array (0 to N_IN * N_OUT - 1) of signed(7 downto 0);
    type brom_t is array (0 to N_OUT - 1) of signed(31 downto 0);
    type xbuf_t is array (0 to N_IN - 1) of signed(7 downto 0);

    impure function init_w return wrom_t is
        constant v : integer_vector := rom_vals(W_INIT, W_FILE, N_IN * N_OUT, 8);
        variable r : wrom_t;
    begin
        for k in r'range loop r(k) := to_signed(v(k), 8); end loop;
        return r;
    end function;
    impure function init_b return brom_t is
        constant v : integer_vector := rom_vals(B_INIT, B_FILE, N_OUT, 32);
        variable r : brom_t;
    begin
        for k in r'range loop r(k) := to_signed(v(k), 32); end loop;
        return r;
    end function;

    constant WROM : wrom_t := init_w;
    constant BROM : brom_t := init_b;

    type state_t is (LOAD, MAC, EMIT);
    signal state    : state_t := LOAD;
    signal xbuf     : xbuf_t;
    signal i_cnt    : natural range 0 to N_IN - 1 := 0;
    signal o_cnt    : natural range 0 to N_OUT - 1 := 0;
    signal issuing  : std_logic := '0';
    -- pipeline stage 1 (registered ROM read)
    signal s1_v, s1_first, s1_last : std_logic := '0';
    signal w_r, x_r : signed(7 downto 0);
    signal acc      : signed(31 downto 0);
    signal ov       : std_logic := '0';
begin
    in_ready  <= '1' when state = LOAD else '0';
    out_valid <= ov;

    process (clk)
        variable a : signed(31 downto 0);
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state <= LOAD; i_cnt <= 0; o_cnt <= 0; issuing <= '0'; s1_v <= '0'; ov <= '0';
            else
                -- stage 1: ROM read of the issued (o, i)
                s1_v     <= issuing;
                if i_cnt = 0 then s1_first <= '1'; else s1_first <= '0'; end if;
                if i_cnt = N_IN - 1 then s1_last <= '1'; else s1_last <= '0'; end if;
                w_r      <= WROM(o_cnt * N_IN + i_cnt);
                x_r      <= xbuf(i_cnt);

                case state is
                    when LOAD =>
                        if in_valid = '1' then
                            xbuf(i_cnt) <= in_data;
                            if i_cnt = N_IN - 1 then
                                i_cnt <= 0; o_cnt <= 0; issuing <= '1'; state <= MAC;
                            else
                                i_cnt <= i_cnt + 1;
                            end if;
                        end if;

                    when MAC =>
                        if issuing = '1' then
                            if i_cnt = N_IN - 1 then
                                issuing <= '0';
                            else
                                i_cnt <= i_cnt + 1;
                            end if;
                        end if;
                        -- stage 2: accumulate
                        if s1_v = '1' then
                            if s1_first = '1' then
                                a := BROM(o_cnt) + w_r * x_r;
                            else
                                a := acc + w_r * x_r;
                            end if;
                            acc <= a;
                            if s1_last = '1' then
                                out_data <= requant(a, M, S, ZP, LO, HI);
                                ov       <= '1';
                                state    <= EMIT;
                            end if;
                        end if;

                    when EMIT =>
                        if out_ready = '1' then
                            ov <= '0';
                            i_cnt <= 0;
                            if o_cnt = N_OUT - 1 then
                                o_cnt <= 0; state <= LOAD;
                            else
                                o_cnt <= o_cnt + 1; issuing <= '1'; state <= MAC;
                            end if;
                        end if;
                end case;
            end if;
        end if;
    end process;
end architecture;
