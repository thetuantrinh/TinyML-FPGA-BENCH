// CMSIS-NN compatible int8 2-D pooling. MODE 0 = arm_max_pool_s8, MODE 1 = arm_avgpool_s8.
// Golden: golden/tfb/cmsis.py max_pool_s8 / avgpool_s8.
// Same generics and behaviour as rtl/vhdl/tfb_pool2d.vhd (see that file for the full description):
//   in : H*W*C int8 (NHWC, one per beat) per frame, buffered in an inferred RAM; out: OH*OW*C int8 (NHWC)
//   windows clipped to the valid input (count = number of valid taps); max: clamp(max), count 0 -> -128;
//   avg: s' = s +/- count/2 (s > 0: +), q = s'/count truncated toward zero (restoring divider), clamp;
//   count 0 -> 0.
// Cycles per frame: H*W*C load beats + OH*OW*C*(KH*KW + 2) for max, OH*OW*C*(KH*KW + 2 + DB) for avg
// (DB = clog2(KH*KW) + 8 divider steps), plus output handshake stalls.
module tfb_pool2d #(
    parameter integer MODE = 0,
    parameter integer H = 1, W = 1, C = 1,
    parameter integer KH = 1, KW = 1, SY = 1, SX = 1, PY = 0, PX = 0,
    parameter integer OH = 1, OW = 1,
    parameter integer ACT_MIN = -128, ACT_MAX = 127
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
    localparam integer NX = H * W * C;
    localparam integer NT = KH * KW;                    // taps per window
    localparam integer CB = tfb_clog2(NT + 1);          // count bits
    localparam integer DB = tfb_clog2(NT) + 8;          // |s'| <= 128*NT + NT/2 < 2^DB
    localparam integer SW = DB + 1;                     // signed sum width

    function [7:0] clamp8;
        input signed [SW-1:0] v;
        begin
            if (v < ACT_MIN)      clamp8 = ACT_MIN;
            else if (v > ACT_MAX) clamp8 = ACT_MAX;
            else                  clamp8 = v[7:0];
        end
    endfunction

    reg signed [7:0] xram [0:NX-1];

    localparam LOAD = 2'd0, WIN = 2'd1, DIV = 2'd2, EMIT = 2'd3;
    reg [1:0] state = LOAD;
    integer ld = 0, oy = 0, ox = 0, ch = 0, ky = 0, kx = 0, dstep = 0;
    reg issuing = 1'b0;
    reg s1_v = 1'b0, s1_in = 1'b0, s1_first = 1'b0, s1_last = 1'b0;
    reg signed [7:0]    x_r;
    reg signed [SW-1:0] acc;
    reg        [CB-1:0] cnt;
    reg        [DB-1:0] dq;                              // dividend shifted out MSB first, quotient shifted in
    reg        [CB-1:0] rm;                              // partial remainder (< cnt)
    reg neg = 1'b0;
    reg ov  = 1'b0;
    // temporaries of the clocked process (blocking)
    reg signed [SW-1:0] a, sp, hn, qs;
    reg        [CB-1:0] n;
    reg        [CB:0]   t;
    reg        [DB-1:0] q;
    reg                 qb;
    integer iy, ix, xa;
    reg xin;

    assign in_ready  = (state == LOAD);
    assign out_valid = ov;

    // tap address of the current counters (combinational)
    always @* begin
        iy = oy * SY - PY + ky;
        ix = ox * SX - PX + kx;
        if (iy >= 0 && iy < H && ix >= 0 && ix < W) begin
            xa = (iy * W + ix) * C + ch; xin = 1'b1;
        end else begin
            xa = 0; xin = 1'b0;
        end
    end

    // input buffer: inferred RAM, one write port (LOAD) and one registered read
    always @(posedge clk) begin
        if (state == LOAD && in_valid) xram[ld] <= in_data;
        x_r <= xram[xa];
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= LOAD; ld <= 0; issuing <= 1'b0; s1_v <= 1'b0; ov <= 1'b0;
            oy <= 0; ox <= 0; ch <= 0; ky <= 0; kx <= 0; dstep <= 0;
        end else begin
            // stage 0 -> 1: registered RAM read and tap flags
            s1_in    <= xin;
            s1_v     <= issuing;
            s1_first <= (ky == 0 && kx == 0);
            s1_last  <= (ky == KH - 1 && kx == KW - 1);

            case (state)
                LOAD: if (in_valid) begin
                    if (ld == NX - 1) begin ld <= 0; issuing <= 1'b1; state <= WIN; end
                    else ld <= ld + 1;
                end
                WIN: begin
                    if (issuing) begin                       // advance the window counters
                        if (kx == KW - 1) begin
                            kx <= 0;
                            if (ky == KH - 1) begin ky <= 0; issuing <= 1'b0; end
                            else ky <= ky + 1;
                        end else kx <= kx + 1;
                    end
                    if (s1_v) begin                          // stage 2: accumulate max or sum, count taps
                        if (s1_first) begin
                            n = {CB{1'b0}};
                            if (MODE == 0) a = -128; else a = 0;
                        end else begin
                            n = cnt; a = acc;
                        end
                        if (s1_in) begin
                            n = n + 1'b1;
                            if (MODE == 0) begin
                                if (x_r > a) a = x_r;         // both signed: sign-extended compare
                            end else
                                a = a + x_r;                  // both signed
                        end
                        acc <= a; cnt <= n;
                        if (s1_last) begin
                            if (n == 0) begin                 // empty window
                                out_data <= (MODE == 0) ? 8'h80 : 8'h00;
                                ov <= 1'b1; state <= EMIT;
                            end else if (MODE == 0) begin
                                out_data <= clamp8(a);
                                ov <= 1'b1; state <= EMIT;
                            end else begin                    // round half away from zero, then divide
                                hn = n >> 1;                  // unsigned -> zero-extended into signed hn
                                if (a > 0) sp = a + hn;
                                else       sp = a - hn;
                                neg <= sp[SW-1];
                                if (sp[SW-1]) sp = -sp;
                                dq <= sp[DB-1:0];
                                rm <= {CB{1'b0}};
                                dstep <= 0; state <= DIV;
                            end
                        end
                    end
                end
                DIV: begin                                   // restoring division |s'| / cnt, one bit per cycle
                    t = {rm, dq[DB-1]};
                    if (t >= {1'b0, cnt}) begin
                        t = t - {1'b0, cnt}; qb = 1'b1;
                    end else
                        qb = 1'b0;
                    rm <= t[CB-1:0];
                    q = {dq[DB-2:0], qb};
                    dq <= q;
                    if (dstep == DB - 1) begin
                        qs = q;                               // unsigned -> zero-extended
                        if (neg) qs = -qs;
                        out_data <= clamp8(qs);
                        ov <= 1'b1; state <= EMIT;
                    end else
                        dstep <= dstep + 1;
                end
                EMIT: if (out_ready) begin
                    ov <= 1'b0;
                    if (ch == C - 1) begin
                        ch <= 0;
                        if (ox == OW - 1) begin
                            ox <= 0;
                            if (oy == OH - 1) begin oy <= 0; state <= LOAD; end
                            else begin oy <= oy + 1; issuing <= 1'b1; state <= WIN; end
                        end else begin ox <= ox + 1; issuing <= 1'b1; state <= WIN; end
                    end else begin ch <= ch + 1; issuing <= 1'b1; state <= WIN; end
                end
                default: state <= LOAD;
            endcase
        end
    end
endmodule
