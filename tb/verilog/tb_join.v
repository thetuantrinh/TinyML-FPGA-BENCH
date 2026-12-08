// File-driven testbench for tfb_join with concurrent independently-stalled A and B input streams.
`timescale 1ns/1ps
module tb_join;
    parameter VEC = ".";
    parameter integer NEXP = 1;
    parameter integer STALL = 1;
    parameter integer NA = 1;
    parameter integer NB = 1;
    parameter integer MODE = 0;

    reg clk = 1'b0, rst = 1'b1;
    reg a_valid = 1'b0, b_valid = 1'b0;
    wire a_ready, b_ready, out_valid, out_ready;
    reg  [7:0] a_data = 0, b_data = 0;
    wire [15:0] out_data;
    reg  [15:0] lfsr = 16'hACE1;
    integer fia, fib, fo, ra, rb, va, vb, ia, ib, n;

    always #5 clk = ~clk;
    always @(posedge clk) lfsr <= {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]};
    assign out_ready = (STALL == 0) || lfsr[3] || lfsr[7];

    tfb_join #(.NA(NA), .NB(NB), .MODE(MODE)) dut (
        .clk(clk), .rst(rst),
        .a_valid(a_valid), .a_ready(a_ready), .a_data(a_data),
        .b_valid(b_valid), .b_ready(b_ready), .b_data(b_data),
        .out_valid(out_valid), .out_ready(out_ready), .out_data(out_data)
    );

    initial begin : drive_a
        fia = $fopen({VEC, "/in.txt"}, "r");
        if (fia == 0) begin $display("cannot open in.txt"); $finish; end
        @(posedge clk); @(posedge clk); rst <= 1'b0;
        while (!$feof(fia)) begin
            for (ia = 0; ia < NA; ia = ia + 1) begin
                ra = $fscanf(fia, "%d\n", va);
                if (ra > 0) begin
                    a_data <= va;
                    if (STALL != 0) while (lfsr[5] && lfsr[9]) @(posedge clk);
                    a_valid <= 1'b1;
                    @(posedge clk);
                    while (!a_ready) @(posedge clk);
                    a_valid <= 1'b0;
                end
            end
            for (ia = 0; ia < NB; ia = ia + 1)
                ra = $fscanf(fia, "%d\n", va);
        end
    end

    initial begin : drive_b
        fib = $fopen({VEC, "/in.txt"}, "r");
        if (fib == 0) begin $display("cannot open in.txt"); $finish; end
        @(posedge clk); @(posedge clk);
        while (!$feof(fib)) begin
            for (ib = 0; ib < NA; ib = ib + 1)
                rb = $fscanf(fib, "%d\n", vb);
            for (ib = 0; ib < NB; ib = ib + 1) begin
                rb = $fscanf(fib, "%d\n", vb);
                if (rb > 0) begin
                    b_data <= vb;
                    if (STALL != 0) while (lfsr[4] && lfsr[10]) @(posedge clk);
                    b_valid <= 1'b1;
                    @(posedge clk);
                    while (!b_ready) @(posedge clk);
                    b_valid <= 1'b0;
                end
            end
        end
    end

    initial begin : collect
        fo = $fopen({VEC, "/out_verilog.txt"}, "w");
        n = 0;
        while (n < NEXP) begin
            @(posedge clk);
            if (out_valid && out_ready) begin
                if (MODE == 0)
                    $fdisplay(fo, "%0d %0d", $signed(out_data[7:0]), $signed(out_data[15:8]));
                else
                    $fdisplay(fo, "%0d", $signed(out_data[7:0]));
                n = n + 1;
            end
        end
        $fclose(fo);
        $display("TB_DONE outputs=%0d", n);
        $finish;
    end

    initial begin #200000000; $display("TB_TIMEOUT"); $finish; end
endmodule
