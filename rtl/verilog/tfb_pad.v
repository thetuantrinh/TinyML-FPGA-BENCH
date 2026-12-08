// CMSIS-NN compatible int8 constant padding of a 4-D NHWC tensor (arm_pad_s8). Golden: golden/tfb/cmsis.py pad_s8.
// Same generics and behaviour as rtl/vhdl/tfb_pad.vhd (see that file for the full description):
//   in : D0*D1*D2*D3 int8 values (row-major) per frame; out: O0*O1*O2*O3 values, Oi = PREi + Di + POSTi,
//   interior positions take the next input beat, pad positions are PAD_VAL. Streaming, no tensor buffer.
// Cycles per frame: O0*O1*O2*O3 (one output beat per cycle without stalls).
module tfb_pad #(
    parameter integer D0 = 1, D1 = 1, D2 = 1, D3 = 1,
    parameter integer PRE0 = 0, PRE1 = 0, PRE2 = 0, PRE3 = 0,
    parameter integer POST0 = 0, POST1 = 0, POST2 = 0, POST3 = 0,
    parameter integer PAD_VAL = 0
) (
    input  wire       clk, rst,
    input  wire       in_valid,
    output wire       in_ready,
    input  wire [7:0] in_data,
    output wire       out_valid,
    input  wire       out_ready,
    output reg  [7:0] out_data
);
    localparam integer O0 = PRE0 + D0 + POST0, O1 = PRE1 + D1 + POST1;
    localparam integer O2 = PRE2 + D2 + POST2, O3 = PRE3 + D3 + POST3;
    localparam [7:0] PADB = PAD_VAL;                    // low 8 bits = two's complement int8
    integer c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    reg ov = 1'b0;
    wire inner = (c0 >= PRE0) && (c0 < PRE0 + D0) && (c1 >= PRE1) && (c1 < PRE1 + D1) &&
                 (c2 >= PRE2) && (c2 < PRE2 + D2) && (c3 >= PRE3) && (c3 < PRE3 + D3);
    wire can  = !ov || out_ready;                       // output register can be loaded this cycle
    wire take = can && (!inner || in_valid);            // one output position is produced this cycle
    assign in_ready  = inner && can;
    assign out_valid = ov;

    always @(posedge clk) begin
        if (rst) begin
            ov <= 1'b0; c0 <= 0; c1 <= 0; c2 <= 0; c3 <= 0;
        end else begin
            if (out_ready) ov <= 1'b0;
            if (take) begin
                ov <= 1'b1;
                out_data <= inner ? in_data : PADB;
                if (c3 == O3 - 1) begin
                    c3 <= 0;
                    if (c2 == O2 - 1) begin
                        c2 <= 0;
                        if (c1 == O1 - 1) begin
                            c1 <= 0;
                            if (c0 == O0 - 1) c0 <= 0;
                            else c0 <= c0 + 1;
                        end else c1 <= c1 + 1;
                    end else c2 <= c2 + 1;
                end else c3 <= c3 + 1;
            end
        end
    end
endmodule
