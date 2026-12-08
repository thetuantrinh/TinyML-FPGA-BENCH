// Streaming requantisation: one int32 accumulator in, one int8 out. Golden: golden/tfb/quant.py
module tfb_requant #(
    parameter integer M = 1, parameter integer S = 0, parameter integer ZP = 0,
    parameter integer LO = -128, parameter integer HI = 127
) (
    input  wire               clk, rst,
    input  wire               in_valid,
    output wire               in_ready,
    input  wire signed [31:0] in_data,
    output wire               out_valid,
    input  wire               out_ready,
    output reg  signed [7:0]  out_data
);
    `include "tfb_func.vh"
    reg ov = 1'b0;
    assign in_ready  = ~ov | out_ready;
    assign out_valid = ov;
    always @(posedge clk) begin
        if (rst) ov <= 1'b0;
        else if (in_valid && (~ov | out_ready)) begin
            out_data <= tfb_requant(in_data, M, S, ZP, LO, HI);
            ov <= 1'b1;
        end else if (out_ready) ov <= 1'b0;
    end
endmodule
