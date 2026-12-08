// File-driven testbench with random stalls (same pattern as the VHDL testbench).
`timescale 1ns/1ps
module tb_dense;
    parameter VEC = ".";
    parameter integer NEXP = 1;
    parameter integer STALL = 1;
    parameter integer N_IN = 16, N_OUT = 8, M = 1, S = 0, ZP = 0, LO = -128, HI = 127;
    `include "tfb_func.vh"
    reg clk = 1'b0, rst = 1'b1;
    reg in_valid = 1'b0;
    wire in_ready, out_valid, out_ready;
    reg signed [7:0] in_data;
    wire signed [7:0] out_data;
    reg [15:0] lfsr = 16'hACE1;
    integer fi, fo, r, n, v, k;
    always #5 clk = ~clk;
    always @(posedge clk) lfsr <= {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]};
    assign out_ready = (STALL == 0) || lfsr[3] || lfsr[7];

    tfb_dense #(.N_IN(N_IN), .N_OUT(N_OUT), .M(M), .S(S), .ZP(ZP), .LO(LO), .HI(HI), .W_FILE({VEC, "/weights.mem"}), .B_FILE({VEC, "/bias.mem"})) dut (.clk(clk), .rst(rst), .in_valid(in_valid), .in_ready(in_ready),
        .out_valid(out_valid), .out_ready(out_ready), .in_data(in_data), .out_data(out_data));

    initial begin : drive
        fi = $fopen({VEC, "/in.txt"}, "r");
        if (fi == 0) begin $display("cannot open in.txt"); $finish; end
        @(posedge clk); @(posedge clk); rst <= 1'b0;
        while (!$feof(fi)) begin
            r = $fscanf(fi, "%d\n", v); in_data <= v;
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
                $fdisplay(fo, "%0d", out_data);
                n = n + 1;
            end
        end
        $fclose(fo);
        $display("TB_DONE outputs=%0d", n);
        $finish;
    end

    initial begin #50000000; $display("TB_TIMEOUT"); $finish; end
endmodule
