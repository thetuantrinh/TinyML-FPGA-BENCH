// Fully connected int8 layer, one MAC per cycle. Golden: golden/tfb/dense.py
//   in : N_IN int8 values (one per beat); out: N_OUT int8 values (one per beat)
//   y[o] = requant(b[o] + sum_i x[i] * W[o][i]); W_FILE: N_OUT*N_IN bytes row-major (o, i); B_FILE: N_OUT int32
module tfb_dense #(
    parameter integer N_IN = 16, parameter integer N_OUT = 8,
    parameter integer M = 1, parameter integer S = 0, parameter integer ZP = 0,
    parameter integer LO = -128, parameter integer HI = 127,
    parameter W_FILE = "weights.mem", parameter B_FILE = "bias.mem"
) (
    input  wire              clk, rst,
    input  wire              in_valid,
    output wire              in_ready,
    input  wire signed [7:0] in_data,
    output wire              out_valid,
    input  wire              out_ready,
    output reg  signed [7:0] out_data
);
    `include "tfb_func.vh"
    reg signed [7:0]  wrom [0:N_IN*N_OUT-1];
    reg signed [31:0] brom [0:N_OUT-1];
    reg signed [7:0]  xbuf [0:N_IN-1];
    initial begin
        $readmemh(W_FILE, wrom);
        $readmemh(B_FILE, brom);
    end

    localparam LOAD = 2'd0, MAC = 2'd1, EMIT = 2'd2;
    reg [1:0] state = LOAD;
    integer i_cnt = 0, o_cnt = 0;
    reg issuing = 1'b0;
    reg s1_v = 1'b0, s1_first = 1'b0, s1_last = 1'b0;
    reg signed [7:0] w_r, x_r;
    reg signed [31:0] acc, a;
    reg ov = 1'b0;

    assign in_ready  = (state == LOAD);
    assign out_valid = ov;

    always @(posedge clk) begin
        if (rst) begin
            state <= LOAD; i_cnt <= 0; o_cnt <= 0; issuing <= 1'b0; s1_v <= 1'b0; ov <= 1'b0;
        end else begin
            // stage 1: ROM read of the issued (o, i)
            s1_v     <= issuing;
            s1_first <= (i_cnt == 0);
            s1_last  <= (i_cnt == N_IN - 1);
            w_r      <= wrom[o_cnt * N_IN + i_cnt];
            x_r      <= xbuf[i_cnt];
            case (state)
                LOAD: if (in_valid) begin
                    xbuf[i_cnt] <= in_data;
                    if (i_cnt == N_IN - 1) begin
                        i_cnt <= 0; o_cnt <= 0; issuing <= 1'b1; state <= MAC;
                    end else i_cnt <= i_cnt + 1;
                end
                MAC: begin
                    if (issuing) begin
                        if (i_cnt == N_IN - 1) issuing <= 1'b0;
                        else i_cnt <= i_cnt + 1;
                    end
                    if (s1_v) begin                      // stage 2: accumulate
                        a = (s1_first ? brom[o_cnt] : acc) + w_r * x_r;
                        acc <= a;
                        if (s1_last) begin
                            out_data <= tfb_requant(a, M, S, ZP, LO, HI);
                            ov <= 1'b1; state <= EMIT;
                        end
                    end
                end
                EMIT: if (out_ready) begin
                    ov <= 1'b0; i_cnt <= 0;
                    if (o_cnt == N_OUT - 1) begin o_cnt <= 0; state <= LOAD; end
                    else begin o_cnt <= o_cnt + 1; issuing <= 1'b1; state <= MAC; end
                end
                default: state <= LOAD;
            endcase
        end
    end
endmodule
