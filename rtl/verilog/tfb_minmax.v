// CMSIS-NN compatible int8 elementwise maximum / minimum. MODE 0 = arm_maximum_s8, MODE 1 = arm_minimum_s8.
// Golden: golden/tfb/cmsis.py maximum_s8 / minimum_s8. Same generics and behaviour as rtl/vhdl/tfb_minmax.vhd:
//   in lane 0 (bits 7..0) = a, lane 1 (bits 15..8) = b; out max(a, b) or min(a, b).
// Throughput 1 element per cycle, latency 1 cycle.
module tfb_minmax #(
    parameter integer MODE = 0
) (
    input  wire        clk, rst,
    input  wire        in_valid,
    output wire        in_ready,
    input  wire [15:0] in_data,
    output wire        out_valid,
    input  wire        out_ready,
    output reg  [7:0]  out_data
);
    reg ov = 1'b0;
    reg signed [7:0] a, b;
    assign in_ready  = ~ov | out_ready;
    assign out_valid = ov;

    always @(posedge clk) begin
        if (rst) ov <= 1'b0;
        else if (in_valid && (~ov | out_ready)) begin
            a = in_data[7:0];
            b = in_data[15:8];
            if ((MODE == 0 && b > a) || (MODE != 0 && b < a)) out_data <= b;   // a, b both signed
            else                                              out_data <= a;
            ov <= 1'b1;
        end else if (out_ready) ov <= 1'b0;
    end
endmodule
