// File-driven testbench with random stalls (same pattern as the VHDL testbench).
`timescale 1ns/1ps
module tb_ncm;
    parameter VEC = ".";
    parameter integer NEXP = 1;
    parameter integer STALL = 1;
    parameter integer C = 4, D = 16, K = 3, F = 4, P_BITS = 16, D_BITS = 24;
    localparam integer LB = (C <= 2) ? 1 : (C <= 4) ? 2 : (C <= 8) ? 3 : (C <= 16) ? 4 : (C <= 32) ? 5 : 6;
    `include "tfb_func.vh"
    reg clk = 1'b0, rst = 1'b1;
    reg in_valid = 1'b0;
    wire in_ready, out_valid, out_ready;
    reg in_op;
    reg [LB-1:0] in_label;
    reg [8*D-1:0] in_data;
    wire [LB-1:0] out_class;
    wire [D_BITS-1:0] out_dist;
    reg [15:0] lfsr = 16'hACE1;
    integer fi, fo, r, n, v, k;
    always #5 clk = ~clk;
    always @(posedge clk) lfsr <= {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]};
    assign out_ready = (STALL == 0) || lfsr[3] || lfsr[7];

    tfb_ncm #(.C(C), .D(D), .K(K), .F(F), .P_BITS(P_BITS), .D_BITS(D_BITS), .LB(LB)) dut (.clk(clk), .rst(rst), .in_valid(in_valid), .in_ready(in_ready),
        .out_valid(out_valid), .out_ready(out_ready), .in_op(in_op), .in_label(in_label), .in_data(in_data), .out_class(out_class), .out_dist(out_dist));

    initial begin : drive
        fi = $fopen({VEC, "/in.txt"}, "r");
        if (fi == 0) begin $display("cannot open in.txt"); $finish; end
        @(posedge clk); @(posedge clk); rst <= 1'b0;
        while (!$feof(fi)) begin
            r = $fscanf(fi, "%d", v); in_op <= v[0];
            r = r + $fscanf(fi, "%d", v); in_label <= v;
            for (k = 0; k < D; k = k + 1) begin r = r + $fscanf(fi, "%d", v); in_data[8*k +: 8] <= v; end
            if (r > 0) begin
                if (STALL != 0) while (lfsr[5] && lfsr[9]) @(posedge clk);
                in_valid <= 1'b1;
                @(posedge clk);
                while (!in_ready) @(posedge clk);
                in_valid <= 1'b0;
            end
        end
    end

    initial begin : collect
        fo = $fopen({VEC, "/out_verilog.txt"}, "w");
        n = 0;
        while (n < NEXP) begin
            @(posedge clk);
            if (out_valid && out_ready) begin
                $fdisplay(fo, "%0d %0d", out_class, out_dist);
                n = n + 1;
            end
        end
        $fclose(fo);
        $display("TB_DONE outputs=%0d", n);
        $finish;
    end

    initial begin #50000000; $display("TB_TIMEOUT"); $finish; end
endmodule
