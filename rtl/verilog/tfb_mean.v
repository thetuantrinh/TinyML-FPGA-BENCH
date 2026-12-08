// TFLM int8 MEAN over the spatial axes (global average pooling); see rtl/vhdl/tfb_mean.vhd.
module tfb_mean #(
    parameter integer H = 1, W = 1, C = 1, IN_ZP = 0, OUT_ZP = 0, MULT = 1073741824, SHIFT = 0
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
    localparam integer NP  = H * W;
    localparam signed [31:0] M32 = MULT;
    localparam ACC_IN = 2'd0, ACC_WR = 2'd1, OUT_WAIT = 2'd2, OUT_EMIT = 2'd3;
    reg signed [31:0] ram [0:C-1];
    reg signed [31:0] rd;
    reg signed [7:0]  x;
    reg [1:0] state = ACC_IN;
    reg ov = 1'b0;
    integer c = 0, p = 0;
    wire signed [31:0] wd = (p == 0) ? {{24{x[7]}}, x} : rd + {{24{x[7]}}, x};
    reg signed [31:0] v, q;
    reg signed [32:0] y;
    localparam signed [31:0] ZPN = IN_ZP * NP;

    assign in_ready  = (state == ACC_IN);
    assign out_valid = ov;

    always @(posedge clk) begin
        if (state == ACC_WR) ram[c] <= wd;
        rd <= ram[c];
    end

    always @(posedge clk) begin
        if (rst) begin state <= ACC_IN; c <= 0; p <= 0; ov <= 1'b0; end
        else case (state)
            ACC_IN: if (in_valid) begin x <= in_data; state <= ACC_WR; end
            ACC_WR: begin
                if (c == C - 1) begin
                    c <= 0;
                    if (p == NP - 1) begin p <= 0; state <= OUT_WAIT; end
                    else begin p <= p + 1; state <= ACC_IN; end
                end else begin c <= c + 1; state <= ACC_IN; end
            end
            OUT_WAIT: state <= OUT_EMIT;
            OUT_EMIT: begin
                if (!ov) begin
                    v = rd - ZPN;                            // int32 wrap
                    if (SHIFT > 0) q = tfb_srdhm(v <<< SHIFT, M32);
                    else           q = tfb_div_pow2(tfb_srdhm(v, M32), -SHIFT);
                    y = q;                                   // sign-extended
                    y = y + OUT_ZP;
                    if (y < -128) y = -128;
                    else if (y > 127) y = 127;
                    out_data <= y[7:0];
                    ov <= 1'b1;
                end else if (out_ready) begin
                    ov <= 1'b0;
                    if (c == C - 1) begin c <= 0; state <= ACC_IN; end
                    else begin c <= c + 1; state <= OUT_WAIT; end
                end
            end
        endcase
    end
endmodule
