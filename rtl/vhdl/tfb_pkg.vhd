-- TinyML-FPGA-BENCH common package (VHDL-2008). Golden reference: golden/tfb/quant.py
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;

package tfb_pkg is
    -- y = clamp(zp + round_half_up((acc * M) >> S), lo, hi), acc int32, M int16, S in 0..47
    function requant(acc : signed(31 downto 0); M, S, ZP, LO, HI : integer) return signed;
    -- Read n hex words (two's complement, bits wide) from a .mem file, one word per line.
    impure function load_hex(fname : string; n, bits : natural) return integer_vector;
    -- ROM contents: INIT if it holds n values (synthesis tools that do not read files during elaboration, e.g.
    -- Quartus Lite, get the data from the generated *_rom package), otherwise read from fname.
    constant NO_INIT : integer_vector := (0 => integer'low);
    impure function rom_vals(init : integer_vector; fname : string; n, bits : natural) return integer_vector;
    function clog2(n : natural) return natural;
    function imax(a, b : integer) return integer;   -- (VHDL-2008 maximum/minimum are not in Quartus Lite)
    function imin(a, b : integer) return integer;

    -- CMSIS-NN / TFLM fixed point (golden/tfb/cmsis.py), default double rounding
    function dhm_nosat(a, b : signed(31 downto 0)) return signed;              -- (a*b + 2^30) >> 31, wrap
    function srdhm(a, b : signed(31 downto 0)) return signed;                  -- saturating, round half away
    function div_pow2(x : signed(31 downto 0); e : natural) return signed;     -- rounding shift, half away
    function cmsis_requant(v, mult : signed(31 downto 0); shift : integer) return signed;
    -- clamp(cmsis_requant(acc) + out_off, act_min, act_max) as int8
    function cmsis_out(acc, mult : signed(31 downto 0); shift, out_off, act_min, act_max : integer) return signed;
    -- cmsis_out split into two pipeline stages (identical result): rq_mul = (acc << max(shift,0)) * mult (64 bit),
    -- rq_fin = rounding high half, rounding right shift by max(-shift,0), offset and clamp.
    function rq_mul(acc, mult : signed(31 downto 0); shift : integer) return signed;
    function rq_fin(p : signed(63 downto 0); shift, out_off, act_min, act_max : integer) return signed;
end package;

package body tfb_pkg is
    function requant(acc : signed(31 downto 0); M, S, ZP, LO, HI : integer) return signed is
        variable p : signed(47 downto 0);
        variable y : signed(47 downto 0);
    begin
        p := acc * to_signed(M, 16);                               -- |p| < 2^46
        if S > 0 then
            p := p + shift_left(to_signed(1, 48), S - 1);         -- < 2^47: no overflow
            p := shift_right(p, S);                                -- arithmetic shift
        end if;
        y := p + to_signed(ZP, 48);
        if y < to_signed(LO, 48) then
            y := to_signed(LO, 48);
        elsif y > to_signed(HI, 48) then
            y := to_signed(HI, 48);
        end if;
        return y(7 downto 0);
    end function;

    impure function load_hex(fname : string; n, bits : natural) return integer_vector is
        file f       : text open read_mode is fname;
        variable l   : line;
        variable v   : bit_vector(4 * ((bits + 3) / 4) - 1 downto 0);  -- bit_vector: hread also in Quartus
        variable res : integer_vector(0 to n - 1) := (others => 0);
    begin
        for k in 0 to n - 1 loop
            readline(f, l);
            hread(l, v);
            res(k) := to_integer(signed(to_stdlogicvector(v(bits - 1 downto 0))));
        end loop;
        return res;
    end function;

    impure function rom_vals(init : integer_vector; fname : string; n, bits : natural) return integer_vector is
        variable r : integer_vector(0 to n - 1);
    begin
        if init'length = n and not (n = 1 and init(init'low) = integer'low) then
            for k in 0 to n - 1 loop r(k) := init(init'low + k); end loop;
            return r;
        end if;
        return load_hex(fname, n, bits);
    end function;

    function imax(a, b : integer) return integer is
    begin
        if a > b then return a; else return b; end if;
    end function;
    function imin(a, b : integer) return integer is
    begin
        if a < b then return a; else return b; end if;
    end function;

    function clog2(n : natural) return natural is
        variable r : natural := 0;
    begin
        while (2 ** r) < n loop
            r := r + 1;
        end loop;
        return r;
    end function;

    function dhm_nosat(a, b : signed(31 downto 0)) return signed is
        variable p : signed(63 downto 0);
    begin
        p := a * b + shift_left(to_signed(1, 64), 30);
        return p(62 downto 31);
    end function;

    function srdhm(a, b : signed(31 downto 0)) return signed is
        variable p : signed(63 downto 0);
        variable q : signed(63 downto 0);
    begin
        if a = x"80000000" and b = x"80000000" then
            return x"7FFFFFFF";
        end if;
        p := a * b;
        if (a(31) xor b(31)) = '1' then
            p := p + (1 - 2 ** 30);
        else
            p := p + 2 ** 30;
        end if;
        if p(63) = '0' then                                    -- C division by 2^31 truncates toward zero
            q := shift_right(p, 31);
        else
            q := -shift_right(-p, 31);
        end if;
        return q(31 downto 0);
    end function;

    function div_pow2(x : signed(31 downto 0); e : natural) return signed is
        variable mask, rem_v, thr, res : signed(31 downto 0);
    begin
        mask  := shift_left(to_signed(1, 32), e) - 1;
        rem_v := x and mask;
        res   := shift_right(x, e);
        thr   := shift_right(mask, 1);
        if res(31) = '1' then
            thr := thr + 1;
        end if;
        if rem_v > thr then
            res := res + 1;
        end if;
        return res;
    end function;

    function cmsis_requant(v, mult : signed(31 downto 0); shift : integer) return signed is
    begin
        if shift > 0 then
            return dhm_nosat(shift_left(v, shift), mult);
        else
            return div_pow2(dhm_nosat(v, mult), -shift);
        end if;
    end function;

    function cmsis_out(acc, mult : signed(31 downto 0); shift, out_off, act_min, act_max : integer) return signed is
        variable y : signed(32 downto 0);
    begin
        y := resize(cmsis_requant(acc, mult, shift), 33) + out_off;
        if y < act_min then
            y := to_signed(act_min, 33);
        elsif y > act_max then
            y := to_signed(act_max, 33);
        end if;
        return y(7 downto 0);
    end function;

    function rq_mul(acc, mult : signed(31 downto 0); shift : integer) return signed is
        variable v : signed(31 downto 0);
    begin
        if shift > 0 then v := shift_left(acc, shift); else v := acc; end if;
        return v * mult;
    end function;

    function rq_fin(p : signed(63 downto 0); shift, out_off, act_min, act_max : integer) return signed is
        variable q : signed(63 downto 0);
        variable r : signed(31 downto 0);
        variable y : signed(32 downto 0);
    begin
        q := p + shift_left(to_signed(1, 64), 30);
        r := q(62 downto 31);
        if shift <= 0 then r := div_pow2(r, -shift); end if;
        y := resize(r, 33) + out_off;
        if y < act_min then
            y := to_signed(act_min, 33);
        elsif y > act_max then
            y := to_signed(act_max, 33);
        end if;
        return y(7 downto 0);
    end function;
end package body;
