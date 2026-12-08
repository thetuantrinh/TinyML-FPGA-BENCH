// CMSIS-NN compatible int8 batch matrix multiply, one MAC per cycle.
// Golden: golden/tfb/cmsis.py batch_matmul_s8 (arm_batch_matmul_s8, adj_x = adj_y = false), N = 1, H = B.
// Same generics and behaviour as rtl/vhdl/tfb_bmm.vhd (see that file for the full description):
//   in : one frame = LHS B*R*K int8 [b][r][k], then RHS B*C*K int8 [b][c][k];  out: B*R*C int8 [b][r][c]
//   y = clamp(cmsis_requant(sum_k (lhs + IN_OFF) * (rhs + FILT_OFF), MULT, SHIFT) + OUT_OFF, ACT_MIN, ACT_MAX)
// No ROM files (both operands are runtime tensors). Cycles per frame: B*(R + C)*K + B*R*C*(K + 3) + stalls.
module tfb_bmm #(
    parameter integer B = 1, R = 1, C = 1, K = 1,
    parameter integer IN_OFF = 0, FILT_OFF = 0, OUT_OFF = 0,
    parameter integer MULT = 1073741824, SHIFT = 0,
    parameter integer ACT_MIN = -128, ACT_MAX = 127
) (
    input  wire              clk, rst,
    input  wire              in_valid,
    output wire              in_ready,
    input  wire        [7:0] in_data,
    output wire              out_valid,
    input  wire              out_ready,
    output reg         [7:0] out_data
);
    `include "tfb_func.vh"
    localparam integer NL = B * R * K, NR = B * C * K;
    localparam signed [31:0] M32 = MULT;

    reg signed [7:0] lram [0:NL-1];
    reg signed [7:0] rram [0:NR-1];

    localparam LOAD = 3'd0, MAC = 3'd1, EMIT = 3'd2, RQ1 = 3'd3, RQ2 = 3'd4;   // RQ1/RQ2: pipelined requant
    reg [2:0] state = LOAD;
    reg signed [63:0] prod;
    reg lhs_ph = 1'b1;                                // loading LHS (1) or RHS (0)
    integer ll = 0, rl = 0;                           // LHS / RHS write addresses
    integer bi = 0, ri = 0, ci = 0, ki = 0;
    reg issuing = 1'b0;
    reg s1_v = 1'b0, s1_first = 1'b0, s1_last = 1'b0;
    reg signed [7:0] l_r, r_r;
    reg signed [31:0] acc, a, p;
    reg signed [9:0] xl, xr;
    reg ov = 1'b0;
    integer la, ra;

    always @* begin
        la = (bi * R + ri) * K + ki;
        ra = (bi * C + ci) * K + ki;
    end

    assign in_ready  = (state == LOAD);
    assign out_valid = ov;

    // operand buffers: two inferred RAMs, one write port and one registered read each
    always @(posedge clk) begin
        if (state == LOAD && in_valid && lhs_ph) lram[ll] <= in_data;
        l_r <= lram[la];
    end

    always @(posedge clk) begin
        if (state == LOAD && in_valid && !lhs_ph) rram[rl] <= in_data;
        r_r <= rram[ra];
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= LOAD; lhs_ph <= 1'b1; ll <= 0; rl <= 0; issuing <= 1'b0; s1_v <= 1'b0; ov <= 1'b0;
            bi <= 0; ri <= 0; ci <= 0; ki <= 0;
        end else begin
            s1_v     <= issuing;
            s1_first <= (ki == 0);
            s1_last  <= (ki == K - 1);

            case (state)
                LOAD: if (in_valid) begin
                    if (lhs_ph) begin
                        if (ll == NL - 1) begin ll <= 0; lhs_ph <= 1'b0; end
                        else ll <= ll + 1;
                    end else begin
                        if (rl == NR - 1) begin rl <= 0; lhs_ph <= 1'b1; issuing <= 1'b1; state <= MAC; end
                        else rl <= rl + 1;
                    end
                end
                MAC: begin
                    if (issuing) begin
                        if (ki == K - 1) begin ki <= 0; issuing <= 1'b0; end
                        else ki <= ki + 1;
                    end
                    if (s1_v) begin
                        xl = l_r; xr = r_r;                  // sign-extended to 10 bits
                        p  = (xl + IN_OFF) * (xr + FILT_OFF);
                        a  = (s1_first ? 32'sd0 : acc) + p;
                        acc <= a;
                        if (s1_last) state <= RQ1;
                    end
                end
                RQ1: begin prod <= tfb_rq_mul(acc, M32, SHIFT); state <= RQ2; end
                RQ2: begin
                    out_data <= tfb_rq_fin(prod, SHIFT, OUT_OFF, ACT_MIN, ACT_MAX);
                    ov <= 1'b1; state <= EMIT;
                end
                EMIT: if (out_ready) begin
                    ov <= 1'b0; issuing <= 1'b1; state <= MAC;
                    if (ci == C - 1) begin
                        ci <= 0;
                        if (ri == R - 1) begin
                            ri <= 0;
                            if (bi == B - 1) begin bi <= 0; issuing <= 1'b0; state <= LOAD; end
                            else bi <= bi + 1;
                        end else ri <= ri + 1;
                    end else ci <= ci + 1;
                end
                default: state <= LOAD;
            endcase
        end
    end
endmodule
