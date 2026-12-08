// Delta (send-on-delta) spike encoder, frames of W steps. Golden: golden/tfb/spiking.py delta_encoder
//   in : NC int8 channels packed (channel c in bits 8c+7..8c); out: 2*NC bits (2c = up, 2c+1 = down)
module tfb_delta_encoder #(parameter integer NC = 3, parameter integer W = 64, parameter integer TH = 8) (
    input  wire              clk, rst,
    input  wire              in_valid,
    output wire              in_ready,
    input  wire [8*NC-1:0]   in_data,
    output wire              out_valid,
    input  wire              out_ready,
    output reg  [2*NC-1:0]   out_data
);
    reg signed [9:0] ref [0:NC-1];
    integer t = 0, c;
    reg ov = 1'b0;
    reg signed [10:0] x, d;
    reg [2*NC-1:0] s;
    assign in_ready  = ~ov | out_ready;
    assign out_valid = ov;
    always @(posedge clk) begin
        if (rst) begin ov <= 1'b0; t <= 0; end
        else if (in_valid && (~ov | out_ready)) begin
            for (c = 0; c < NC; c = c + 1) begin
                x = $signed(in_data[8*c +: 8]);
                if (t == 0) begin
                    ref[c] <= x; s[2*c] = 1'b0; s[2*c+1] = 1'b0;
                end else begin
                    d = x - ref[c];
                    s[2*c]   = (d >= TH);
                    s[2*c+1] = (d <= -TH);
                    if (d >= TH)       ref[c] <= ref[c] + TH;
                    else if (d <= -TH) ref[c] <= ref[c] - TH;
                end
            end
            out_data <= s; ov <= 1'b1;
            t <= (t == W - 1) ? 0 : t + 1;
        end else if (out_ready) ov <= 1'b0;
    end
endmodule
