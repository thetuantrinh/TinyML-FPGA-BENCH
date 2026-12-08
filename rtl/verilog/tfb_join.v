// Two-input stream join (zip for elementwise ops, cat for concatenation); see rtl/vhdl/tfb_join.vhd.
module tfb_join #(parameter integer NA = 1, parameter integer NB = 1, parameter integer MODE = 0) (
    input  wire        clk, rst,
    input  wire        a_valid,
    output wire        a_ready,
    input  wire [7:0]  a_data,
    input  wire        b_valid,
    output wire        b_ready,
    input  wire [7:0]  b_data,
    output wire        out_valid,
    input  wire        out_ready,
    output reg  [15:0] out_data
);
    localparam integer NOUT = NA + MODE * NB;
    reg [7:0] ram_a [0:NA-1];
    reg [7:0] ram_b [0:NB-1];
    integer wa = 0, wb = 0, ra = 0, rb = 0, oc = 0;
    reg fa = 1'b0, fb = 1'b0, emit = 1'b0, ov = 1'b0;
    reg [7:0] rda, rdb;
    assign a_ready   = !fa;
    assign b_ready   = !fb;
    assign out_valid = ov;
    wire adv   = emit && (!ov || out_ready);
    wire sel_b = (MODE == 1) && (oc >= NA);
    wire ada   = adv && !sel_b;
    wire adb   = adv && (MODE == 0 || sel_b);
    wire [31:0] nra = ada ? ((ra == NA - 1) ? 0 : ra + 1) : ra;
    wire [31:0] nrb = adb ? ((rb == NB - 1) ? 0 : rb + 1) : rb;

    always @(posedge clk) begin
        if (!fa && a_valid) ram_a[wa] <= a_data;
        if (!fb && b_valid) ram_b[wb] <= b_data;
        rda <= ram_a[nra];
        rdb <= ram_b[nrb];
    end

    always @(posedge clk) begin
        if (rst) begin
            wa <= 0; wb <= 0; fa <= 1'b0; fb <= 1'b0; ra <= 0; rb <= 0; oc <= 0; emit <= 1'b0; ov <= 1'b0;
        end else begin
            if (!fa && a_valid) begin
                if (wa == NA - 1) begin wa <= 0; fa <= 1'b1; end else wa <= wa + 1;
            end
            if (!fb && b_valid) begin
                if (wb == NB - 1) begin wb <= 0; fb <= 1'b1; end else wb <= wb + 1;
            end
            if (!emit && fa && fb) emit <= 1'b1;
            if (out_ready) ov <= 1'b0;
            if (adv) begin
                ov <= 1'b1;
                if (MODE == 0)  out_data <= {rdb, rda};
                else if (sel_b) out_data <= {8'h00, rdb};
                else            out_data <= {8'h00, rda};
                ra <= nra; rb <= nrb;
                if (oc == NOUT - 1) begin oc <= 0; emit <= 1'b0; fa <= 1'b0; fb <= 1'b0; end
                else oc <= oc + 1;
            end
        end
    end
endmodule
