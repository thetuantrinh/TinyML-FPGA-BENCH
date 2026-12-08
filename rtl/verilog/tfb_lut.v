// int8 -> int8 lookup table for any elementwise unary op; see rtl/vhdl/tfb_lut.vhd.
// LUT_FILE: 256 bytes, entry k is the output for x = k - 128. 1 element/cycle, latency 1.
module tfb_lut #(parameter LUT_FILE = "lut.mem") (
    input  wire       clk, rst,
    input  wire       in_valid,
    output wire       in_ready,
    input  wire [7:0] in_data,
    output wire       out_valid,
    input  wire       out_ready,
    output reg  [7:0] out_data
);
    reg [7:0] rom [0:255];
    initial $readmemh(LUT_FILE, rom);
    reg ov = 1'b0;
    wire rdy = !ov || out_ready;
    assign in_ready  = rdy;
    assign out_valid = ov;
    always @(posedge clk) begin
        if (rst) ov <= 1'b0;
        else if (rdy) begin
            ov <= in_valid;
            if (in_valid) out_data <= rom[{~in_data[7], in_data[6:0]}];     // x + 128
        end
    end
endmodule
