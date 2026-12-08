// Layer of H LIF neurons, frames of W steps. Golden: golden/tfb/spiking.py lif_layer
//   in : H signed currents of I_BITS packed (neuron j in bits I_BITS*j +: I_BITS); out: H spike bits
//   V = V - (V >>> K) + I ; s = V >= TH ; V -= TH where s ; V = 0 at the frame start
module tfb_lif_layer #(
    parameter integer H = 8, parameter integer W = 64, parameter integer K = 3, parameter integer TH = 20,
    parameter integer I_BITS = 10, parameter integer V_BITS = 16
) (
    input  wire                 clk, rst,
    input  wire                 in_valid,
    output wire                 in_ready,
    input  wire [H*I_BITS-1:0]  in_data,
    output wire                 out_valid,
    input  wire                 out_ready,
    output reg  [H-1:0]         out_data
);
    reg signed [V_BITS-1:0] V [0:H-1];
    integer t = 0, j;
    reg ov = 1'b0;
    reg signed [V_BITS-1:0] vo, vn, ii;
    reg [H-1:0] s;
    initial for (j = 0; j < H; j = j + 1) V[j] = 0;
    assign in_ready  = ~ov | out_ready;
    assign out_valid = ov;
    always @(posedge clk) begin
        if (rst) begin
            ov <= 1'b0; t <= 0;
            for (j = 0; j < H; j = j + 1) V[j] <= 0;
        end else if (in_valid && (~ov | out_ready)) begin
            for (j = 0; j < H; j = j + 1) begin
                vo = (t == 0) ? 0 : V[j];
                ii = $signed(in_data[I_BITS*j +: I_BITS]);    // sign-extended to V_BITS
                vn = vo - (vo >>> K) + ii;
                if (vn >= TH) begin s[j] = 1'b1; vn = vn - TH; end
                else s[j] = 1'b0;
                V[j] <= vn;
            end
            out_data <= s; ov <= 1'b1;
            t <= (t == W - 1) ? 0 : t + 1;
        end else if (out_ready) ov <= 1'b0;
    end
endmodule
