// TinyML-FPGA-BENCH common functions (included inside modules). Golden: golden/tfb/quant.py
// y = clamp(zp + round_half_up((acc * M) >> S), lo, hi), acc int32, M int16, S in 0..47
function signed [7:0] tfb_requant;
    input signed [31:0] acc;
    input integer m, s, zp, lo, hi;
    reg signed [47:0] p, y, mm;
    begin
        mm = m;                                   // sign-extended int16 value
        p  = acc * mm;                            // |p| < 2^46
        if (s > 0) begin
            p = p + (48'sd1 <<< (s - 1));         // < 2^47: no overflow
            p = p >>> s;                          // arithmetic shift
        end
        y = p + zp;
        if (y < lo)      y = lo;
        else if (y > hi) y = hi;
        tfb_requant = y[7:0];
    end
endfunction

function integer tfb_clog2;
    input integer n;
    integer r;
    begin
        r = 0;
        while ((1 << r) < n) r = r + 1;
        tfb_clog2 = r;
    end
endfunction

// ---------------------------------------------------------------- CMSIS-NN / TFLM fixed point (golden/tfb/cmsis.py)
// (a*b + 2^30) >> 31, truncated to 32 bits
function signed [31:0] tfb_dhm_nosat;
    input signed [31:0] a, b;
    reg signed [63:0] p;
    begin
        p = a * b;
        p = p + 64'sd1073741824;
        tfb_dhm_nosat = p[62:31];
    end
endfunction

// saturating rounding doubling high multiply (round half away from zero)
function signed [31:0] tfb_srdhm;
    input signed [31:0] a, b;
    reg signed [63:0] p;
    begin
        if (a == 32'sh80000000 && b == 32'sh80000000)
            tfb_srdhm = 32'sh7fffffff;
        else begin
            p = a * b;
            if (a[31] ^ b[31]) p = p + (64'sd1 - 64'sd1073741824);
            else               p = p + 64'sd1073741824;
            if (!p[63]) p = p >>> 31;
            else        p = -((-p) >>> 31);
            tfb_srdhm = p[31:0];
        end
    end
endfunction

// rounding arithmetic shift right by e (0..31), midpoint away from zero
function signed [31:0] tfb_div_pow2;
    input signed [31:0] x;
    input integer e;
    reg signed [31:0] mask, rem, res, thr;
    begin
        mask = (32'sd1 <<< e) - 32'sd1;
        rem  = x & mask;
        res  = x >>> e;
        thr  = mask >>> 1;
        if (res < 0) thr = thr + 32'sd1;
        if (rem > thr) res = res + 32'sd1;
        tfb_div_pow2 = res;
    end
endfunction

function signed [31:0] tfb_cmsis_requant;
    input signed [31:0] v, m;
    input integer sh;
    reg signed [31:0] vs;
    begin
        if (sh > 0) begin
            vs = v <<< sh;
            tfb_cmsis_requant = tfb_dhm_nosat(vs, m);
        end else
            tfb_cmsis_requant = tfb_div_pow2(tfb_dhm_nosat(v, m), -sh);
    end
endfunction

// clamp(cmsis_requant(acc) + off, lo, hi) as int8
function signed [7:0] tfb_cmsis_out;
    input signed [31:0] acc, m;
    input integer sh, off, lo, hi;
    reg signed [32:0] y;
    begin
        y = tfb_cmsis_requant(acc, m, sh);
        y = y + off;
        if (y < lo)      y = lo;
        else if (y > hi) y = hi;
        tfb_cmsis_out = y[7:0];
    end
endfunction

// tfb_cmsis_out split into two pipeline stages (identical result): tfb_rq_mul = (acc << max(sh,0)) * m (64 bit),
// tfb_rq_fin = rounding high half, rounding right shift by max(-sh,0), offset and clamp.
function signed [63:0] tfb_rq_mul;
    input signed [31:0] acc, m;
    input integer sh;
    reg signed [31:0] v;
    begin
        v = (sh > 0) ? (acc <<< sh) : acc;
        tfb_rq_mul = v * m;
    end
endfunction

function signed [7:0] tfb_rq_fin;
    input signed [63:0] p;
    input integer sh, off, lo, hi;
    reg signed [63:0] q;
    reg signed [31:0] r;
    reg signed [32:0] y;
    begin
        q = p + (64'sd1 <<< 30);
        r = q[62:31];
        if (sh <= 0) r = tfb_div_pow2(r, -sh);
        y = r;
        y = y + off;
        if (y < lo)      y = lo;
        else if (y > hi) y = hi;
        tfb_rq_fin = y[7:0];
    end
endfunction
