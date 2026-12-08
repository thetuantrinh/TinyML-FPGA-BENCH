// File-driven testbench for tfb_fork with independent pseudo-random stalls on input and both outputs.
`timescale 1ns/1ps
module tb_fork;
    parameter VEC = ".";
    parameter integer NEXP = 1;
    parameter integer STALL = 1;
    parameter integer WIDTH = 8;

    reg clk = 1'b0, rst = 1'b1;
    reg in_valid = 1'b0;
    wire in_ready, a_valid, a_ready, b_valid, b_ready;
    reg  [WIDTH-1:0] in_data = 0;
    wire [WIDTH-1:0] a_data, b_data;
    reg  [15:0] lfsr = 16'hACE1;
    integer fi, fo, r, v0, na, nb, k;
    integer a_buf [0:4095];
    integer b_buf [0:4095];

    always #5 clk = ~clk;
    always @(posedge clk) lfsr <= {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]};
    assign a_ready = (STALL == 0) || lfsr[3] || lfsr[7];
    assign b_ready = (STALL == 0) || lfsr[2] || lfsr[11];

    tfb_fork #(.WIDTH(WIDTH)) dut (
        .clk(clk), .rst(rst),
        .in_valid(in_valid), .in_ready(in_ready), .in_data(in_data),
        .a_valid(a_valid), .a_ready(a_ready), .a_data(a_data),
        .b_valid(b_valid), .b_ready(b_ready), .b_data(b_data)
    );

    initial begin : drive
        fi = $fopen({VEC, "/in.txt"}, "r");
        if (fi == 0) begin $display("cannot open in.txt"); $finish; end
        @(posedge clk); @(posedge clk); rst <= 1'b0;
        while (!$feof(fi)) begin
            r = $fscanf(fi, "%d\n", v0);
            if (r > 0) begin
                in_data <= v0;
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
        na = 0;
        nb = 0;
        while (na < NEXP || nb < NEXP) begin
            @(posedge clk);
            if (a_valid && a_ready) begin
                a_buf[na] = $signed(a_data);
                na = na + 1;
            end
            if (b_valid && b_ready) begin
                b_buf[nb] = $signed(b_data);
                nb = nb + 1;
            end
        end
        for (k = 0; k < NEXP; k = k + 1)
            $fdisplay(fo, "%0d %0d", a_buf[k], b_buf[k]);
        $fclose(fo);
        $display("TB_DONE outputs=%0d", NEXP);
        $finish;
    end

    initial begin #200000000; $display("TB_TIMEOUT"); $finish; end
endmodule
