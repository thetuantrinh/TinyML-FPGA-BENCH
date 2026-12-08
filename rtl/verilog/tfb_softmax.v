// CMSIS-NN compatible int8 softmax (arm_softmax_s8), sequential low-area datapath. Golden: golden/tfb/cmsis.py
// softmax_s8. Same generics and behaviour as rtl/vhdl/tfb_softmax.vhd (see that file for the full description):
// rows of ROW int8 in, ROW int8 out; one shared 32x32 srdhm unit evaluates exp_on_negative_values and
// one_over_one_plus_x as micro-sequences; exp is recomputed in the output pass (only a ROW-byte RAM).
// Cycles per row (no stalls, all elements >= DIFF_MIN): 31*ROW + 10.
module tfb_softmax #(
    parameter integer ROW      = 1,
    parameter integer MULT     = 1073741824,
    parameter integer SHIFT    = 0,
    parameter integer DIFF_MIN = -128
) (
    input  wire       clk, rst,
    input  wire       in_valid,
    output wire       in_ready,
    input  wire [7:0] in_data,
    output wire       out_valid,
    input  wire       out_ready,
    output reg  [7:0] out_data
);
    `include "tfb_func.vh"

    // saturating left shift by e > 0 (gemmlowp SaturatingRoundingMultiplyByPOT)
    function signed [31:0] sm_mul_pow2;
        input signed [31:0] v;
        input integer e;
        reg signed [31:0] thr;
        begin
            thr = (32'sd1 <<< (31 - e)) - 32'sd1;
            if (v > thr)       sm_mul_pow2 = 32'sh7fffffff;
            else if (v < -thr) sm_mul_pow2 = 32'sh80000000;
            else               sm_mul_pow2 = v <<< e;
        end
    endfunction

    function integer sm_clz32;
        input [31:0] v;
        integer k;
        begin
            sm_clz32 = 32;
            for (k = 0; k < 32; k = k + 1)
                if (v[k]) sm_clz32 = 31 - k;          // highest set bit wins
        end
    endfunction

    function signed [31:0] sm_exp_c;
        input integer k;
        begin
            case (k)
                0: sm_exp_c = 32'sd1672461947;
                1: sm_exp_c = 32'sd1302514674;
                2: sm_exp_c = 32'sd790015084;
                3: sm_exp_c = 32'sd290630308;
                4: sm_exp_c = 32'sd39332535;
                5: sm_exp_c = 32'sd720401;
                default: sm_exp_c = 32'sd242;
            endcase
        end
    endfunction

    localparam [2:0] S_LOAD = 3'd0, S_PRE = 3'd1, S_SUM = 3'd2, S_RECIP = 3'd3, S_OUT = 3'd4, S_EMIT = 3'd5;
    reg [2:0] state = S_LOAD;
    integer ld = 0, idx = 0, st = 0, bits = 0, ra;
    reg lastf = 1'b0;
    reg signed [7:0] mx = 8'sd0;
    reg signed [7:0] x_r;
    reg signed [7:0] xram [0:ROW-1];

    reg signed [31:0] val = 0, x = 0, x2 = 0, t = 0, res = 0, y = 0;
    reg [6:0] remb = 7'd0;
    reg vz = 1'b0;
    reg signed [31:0] sum = 0, half = 0, xo = 0, b = 0, scale = 0;
    reg outz = 1'b0;
    reg ov = 1'b0;

    reg  signed [31:0] ma, mb;
    reg  signed [31:0] mp;
    // shared multiplier, pipelined: the 64-bit product is registered (phase 0) and rounded in phase 1; every
    // micro-step of S_SUM / S_OUT / S_RECIP therefore takes two cycles (ph = 0, 1)
    reg  signed [63:0] prod_r = 64'sd0, pq;
    reg  sat_r = 1'b0, neg_r = 1'b0, ph = 1'b0;
    wire signed [31:0] diff;
    wire ok, adv;
    wire signed [31:0] vmq, x_c, rem_c, e_c;

    assign diff  = x_r - mx;                                    // both signed: sign-extended to 32 bits
    assign ok    = (diff >= DIFF_MIN);
    // x = (val mod 2^24 - 2^24) << 5 + 2^28 ; remainder = (val mod 2^24 - 2^24) - val
    assign vmq   = $signed({8'd0, val[23:0]}) - 32'sd16777216;
    assign x_c   = (vmq <<< 5) + 32'sd268435456;
    assign rem_c = vmq - val;
    assign e_c   = vz ? 32'sh7fffffff : res;

    // operand select of the shared srdhm unit
    always @* begin
        ma = x2; mb = x2;
        if (state == S_RECIP) begin
            case (st)
                1:       begin ma = half; mb = -32'sd1010580540; end
                2, 4, 6: begin ma = half; mb = xo; end
                default: begin ma = xo;   mb = b; end
            endcase
        end else begin
            case (st)
                0:  begin ma = diff <<< SHIFT; mb = MULT; end
                1:  begin ma = x_c; mb = x_c; end
                2:  begin ma = x2;  mb = x2; end
                3:  begin ma = x2;  mb = x; end
                4:  begin ma = t;   mb = 32'sd715827883; end
                5:  begin ma = 32'sd1895147668; mb = x + t; end
                6, 7, 8, 9, 10, 11, 12: begin ma = res; mb = sm_exp_c(st - 6); end
                default: begin ma = scale; mb = e_c; end
            endcase
        end
    end
    always @(posedge clk) begin
        prod_r <= ma * mb;
        sat_r  <= (ma == 32'sh80000000) && (mb == 32'sh80000000);
        neg_r  <= ma[31] ^ mb[31];
    end
    always @* begin                                   // second half of tfb_srdhm, same result
        pq = prod_r + (neg_r ? (64'sd1 - 64'sd1073741824) : 64'sd1073741824);
        pq = pq[63] ? -((-pq) >>> 31) : (pq >>> 31);
        mp = sat_r ? 32'sh7fffffff : pq[31:0];
    end

    // input buffer: inferred RAM, one write port (LOAD), one registered read with combinational address.
    // The read address runs one element ahead at micro-step 0, so x_r always holds element idx at step 0.
    assign adv = (state == S_SUM || state == S_OUT) && st == 0 && ph;
    always @* begin
        if (adv && idx == ROW - 1) ra = 0;
        else if (adv)              ra = idx + 1;
        else                       ra = idx;
    end
    always @(posedge clk) begin
        if (state == S_LOAD && in_valid) xram[ld] <= in_data;
        x_r <= xram[ra];
    end

    assign in_ready  = (state == S_LOAD);
    assign out_valid = ov;

    reg signed [33:0] sv, tv;
    reg signed [31:0] vv, o;
    integer hd;

    always @(posedge clk) begin
        if (rst) begin
            state <= S_LOAD; ld <= 0; idx <= 0; st <= 0; ov <= 1'b0; sum <= 32'sd0;
            lastf <= 1'b0; outz <= 1'b0; ph <= 1'b0;
        end else begin
            ph <= (state == S_SUM || state == S_OUT || state == S_RECIP) ? ~ph : 1'b0;
            case (state)
                S_LOAD: if (in_valid) begin
                    if (ld == 0 || $signed(in_data) > mx) mx <= in_data;
                    if (ld == ROW - 1) begin ld <= 0; state <= S_PRE; end
                    else ld <= ld + 1;
                end

                S_PRE: begin                                      // x_r <= xram[0]
                    idx <= 0; st <= 0; sum <= 32'sd0; state <= S_SUM;
                end

                S_SUM, S_OUT: if (ph) begin
                    case (st)
                        0: begin
                            if (idx == ROW - 1) begin idx <= 0; lastf <= 1'b1; end
                            else begin idx <= idx + 1; lastf <= 1'b0; end
                            val <= mp;
                            if (!ok || (state == S_OUT && outz)) begin
                                if (state == S_SUM) begin
                                    if (idx == ROW - 1) begin st <= 0; state <= S_RECIP; end
                                end else begin
                                    out_data <= 8'h80; ov <= 1'b1; state <= S_EMIT;
                                end
                            end else
                                st <= 1;
                        end
                        1: begin
                            x <= x_c; x2 <= mp; remb <= rem_c[30:24];
                            vz <= (val == 32'sd0);
                            st <= 2;
                        end
                        2: begin t <= mp; st <= 3; end
                        3: begin t <= tfb_div_pow2(t, 2) + mp; st <= 4; end
                        4: begin t <= tfb_div_pow2(mp + x2, 1); st <= 5; end
                        5: begin res <= 32'sd1895147668 + mp; st <= 6; end
                        6, 7, 8, 9, 10, 11, 12: begin
                            if (remb[st - 6]) res <= mp;
                            st <= st + 1;
                        end
                        13: begin
                            if (state == S_SUM) begin
                                sum <= sum + tfb_div_pow2(e_c, 12);
                                st <= 0;
                                if (lastf) state <= S_RECIP;
                            end else begin
                                y <= mp; st <= 14;
                            end
                        end
                        default: begin                            // 14
                            o = tfb_div_pow2(y, bits) - 32'sd128;
                            if (o > 32'sd127)       out_data <= 8'h7f;
                            else if (o < -32'sd128) out_data <= 8'h80;
                            else                    out_data <= o[7:0];
                            ov <= 1'b1; st <= 0; state <= S_EMIT;
                        end
                    endcase
                end

                S_RECIP: if (ph) begin
                    case (st)
                        0: begin
                            hd = sm_clz32(sum);
                            if (sum > 32'sd0) vv = (sum << hd) - 32'sh80000000;      // wraps like int32
                            else              vv = 32'sh80000000;
                            // half_denominator = (int32)((v + Q31_MAX +/- 1) / 2), C division truncating
                            sv = vv + 34'sd2147483647;                                // vv sign-extended
                            if (!sv[33]) tv = (sv + 34'sd1) >>> 1;
                            else         tv = -((34'sd1 - sv) >>> 1);
                            half <= tv[31:0];
                            if (hd < 4) begin outz <= 1'b1; bits <= 31; end
                            else        begin outz <= 1'b0; bits <= 35 - hd; end
                            st <= 1;
                        end
                        1:       begin xo <= 32'sd1515870810 + mp; st <= 2; end
                        2, 4, 6: begin b <= 32'sd536870912 - mp; st <= st + 1; end
                        3, 5, 7: begin xo <= xo + sm_mul_pow2(mp, 2); st <= st + 1; end
                        default: begin scale <= sm_mul_pow2(xo, 1); st <= 0; state <= S_OUT; end
                    endcase
                end

                S_EMIT: if (out_ready) begin
                    ov <= 1'b0;
                    if (lastf) state <= S_LOAD;
                    else       state <= S_OUT;
                end

                default: state <= S_LOAD;
            endcase
        end
    end
endmodule
