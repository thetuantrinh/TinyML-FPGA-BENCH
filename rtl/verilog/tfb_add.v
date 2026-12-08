// CMSIS-NN compatible int8 elementwise add (arm_elementwise_add_s8). Golden: golden/tfb/cmsis.py elementwise_add_s8.
// Same generics and behaviour as rtl/vhdl/tfb_add.vhd (see that file for the full description):
//   in lane 0 (bits 7..0) = a, lane 1 (bits 15..8) = b; one int8 out per beat
//   y = clamp(requant(requant((a+A_OFF)<<LEFT_SHIFT, A_MULT, A_SHIFT)
//                   + requant((b+B_OFF)<<LEFT_SHIFT, B_MULT, B_SHIFT), OUT_MULT, OUT_SHIFT) + OUT_OFF, ACT_MIN, ACT_MAX)
// One shared requantisation unit (one 32x32 multiplier), cycles RA (accept, a), RB (b, sum), RO (output).
// Throughput: 3 cycles per element, latency 3 cycles.
module tfb_add #(
    parameter integer A_OFF = 0, A_MULT = 0, A_SHIFT = 0,
    parameter integer B_OFF = 0, B_MULT = 0, B_SHIFT = 0,
    parameter integer LEFT_SHIFT = 0,
    parameter integer OUT_OFF = 0, OUT_MULT = 0, OUT_SHIFT = 0,
    parameter integer ACT_MIN = -128, ACT_MAX = 127
) (
    input  wire        clk, rst,
    input  wire        in_valid,
    output wire        in_ready,
    input  wire [15:0] in_data,
    output wire        out_valid,
    input  wire        out_ready,
    output reg  [7:0]  out_data
);
    `include "tfb_func.vh"
    localparam integer A_LS = (A_SHIFT > 0) ? A_SHIFT : 0, A_RS = (A_SHIFT < 0) ? -A_SHIFT : 0;
    localparam integer B_LS = (B_SHIFT > 0) ? B_SHIFT : 0, B_RS = (B_SHIFT < 0) ? -B_SHIFT : 0;
    localparam integer O_LS = (OUT_SHIFT > 0) ? OUT_SHIFT : 0, O_RS = (OUT_SHIFT < 0) ? -OUT_SHIFT : 0;
    localparam signed [31:0] AM = A_MULT, BM = B_MULT, OM = OUT_MULT;

    // (x + off) << LEFT_SHIFT, wrapped to 32 bits
    function signed [31:0] pre;
        input signed [7:0] x;
        input integer off;
        reg signed [31:0] v;
        begin
            v = x;                       // sign-extended
            v = v + off;
            pre = v <<< LEFT_SHIFT;
        end
    endfunction

    localparam RA = 2'd0, RB = 2'd1, RO = 2'd2;
    reg [1:0] state = RA;
    reg signed [7:0]  b_r;
    reg signed [31:0] ia, sum;
    reg ov = 1'b0;
    // shared requantisation unit
    reg signed [31:0] rq_v, rq_m, rq_s, rq_y;
    integer rq_ls, rq_rs;
    reg signed [32:0] y;

    assign in_ready  = (state == RA);
    assign out_valid = ov;

    // operand multiplexer of the shared unit
    always @* begin
        case (state)
            RA:      begin rq_v = pre($signed(in_data[7:0]), A_OFF); rq_m = AM; rq_ls = A_LS; rq_rs = A_RS; end
            RB:      begin rq_v = pre(b_r, B_OFF);                   rq_m = BM; rq_ls = B_LS; rq_rs = B_RS; end
            default: begin rq_v = sum;                               rq_m = OM; rq_ls = O_LS; rq_rs = O_RS; end
        endcase
        rq_s = rq_v <<< rq_ls;
        rq_y = tfb_div_pow2(tfb_dhm_nosat(rq_s, rq_m), rq_rs);
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= RA; ov <= 1'b0;
        end else begin
            if (out_ready) ov <= 1'b0;
            case (state)
                RA: if (in_valid) begin
                    ia <= rq_y; b_r <= in_data[15:8]; state <= RB;
                end
                RB: begin
                    sum <= ia + rq_y; state <= RO;        // 32-bit wrap, as CMSIS-NN
                end
                RO: if (!ov || out_ready) begin
                    y = rq_y;                              // sign-extended
                    y = y + OUT_OFF;
                    if (y < ACT_MIN)      y = ACT_MIN;
                    else if (y > ACT_MAX) y = ACT_MAX;
                    out_data <= y[7:0];
                    ov <= 1'b1; state <= RA;
                end
                default: state <= RA;
            endcase
        end
    end
endmodule
