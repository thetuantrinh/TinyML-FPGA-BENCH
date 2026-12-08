// int8 clamp / fused activation: y = clamp(x, LO, HI). Covers arm_relu_q7 (LO = 0, HI = 127),
// arm_relu6_s8 (LO = 0, HI = 6) and any fused activation range. Golden: golden/tfb/cmsis.py relu_q7 / relu6_s8.
// Same generics and behaviour as rtl/vhdl/tfb_clamp.vhd. Throughput 1 element per cycle, latency 1 cycle.
module tfb_clamp #(
    parameter integer LO = -128, HI = 127
) (
    input  wire       clk, rst,
    input  wire       in_valid,
    output wire       in_ready,
    input  wire [7:0] in_data,
    output wire       out_valid,
    input  wire       out_ready,
    output reg  [7:0] out_data
);
    reg ov = 1'b0;
    reg signed [7:0] x;
    assign in_ready  = ~ov | out_ready;
    assign out_valid = ov;

    always @(posedge clk) begin
        if (rst) ov <= 1'b0;
        else if (in_valid && (~ov | out_ready)) begin
            x = in_data;
            if (x < LO)      x = LO;            // x signed, LO integer: signed compare
            else if (x > HI) x = HI;
            out_data <= x;
            ov <= 1'b1;
        end else if (out_ready) ov <= 1'b0;
    end
endmodule
