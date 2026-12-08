// CMSIS-NN compatible int8 elementwise multiply (arm_elementwise_mul_s8). Golden: golden/tfb/cmsis.py elementwise_mul_s8.
// Same generics and behaviour as rtl/vhdl/tfb_mul.vhd:
//   in lane 0 (bits 7..0) = a, lane 1 (bits 15..8) = b; one int8 out per beat
//   y = clamp(requant((a + A_OFF) * (b + B_OFF), OUT_MULT, OUT_SHIFT) + OUT_OFF, ACT_MIN, ACT_MAX)
// Two-stage pipeline with a global enable: 1 element per cycle, latency 2 cycles.
module tfb_mul #(
    parameter integer A_OFF = 0, B_OFF = 0, OUT_OFF = 0, OUT_MULT = 0, OUT_SHIFT = 0,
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
    localparam signed [31:0] OM = OUT_MULT;
    wire en;
    reg v1 = 1'b0, ov = 1'b0;
    reg signed [31:0] p_r;
    reg signed [9:0]  xa, xb;

    assign en        = ~ov | out_ready;              // the pipeline advances
    assign in_ready  = en;
    assign out_valid = ov;

    always @(posedge clk) begin
        if (rst) begin
            v1 <= 1'b0; ov <= 1'b0;
        end else if (en) begin
            xa = $signed(in_data[7:0]);                 // sign-extended to 10 bits
            xa = xa + A_OFF;                             // -256..255
            xb = $signed(in_data[15:8]);
            xb = xb + B_OFF;
            p_r <= xa * xb;                              // signed, evaluated at 32 bits
            v1  <= in_valid;
            out_data <= tfb_cmsis_out(p_r, OM, OUT_SHIFT, OUT_OFF, ACT_MIN, ACT_MAX);
            ov <= v1;
        end
    end
endmodule
