// CMSIS-NN compatible int8 4-D transpose (arm_transpose_s8). Golden: golden/tfb/cmsis.py transpose_s8.
// Same generics and behaviour as rtl/vhdl/tfb_transpose.vhd (see that file for the full description):
//   in : D0*D1*D2*D3 int8 values (row-major) per frame; out: transposed tensor, output dim i = input dim Pi.
//   Frame buffered in an inferred RAM, read back by a permuted address generator (additions of constant strides,
//   look-ahead read address so back-pressure only holds the address).
// Cycles per frame: N load beats + N output beats + 1 (N = D0*D1*D2*D3), without stalls.
module tfb_transpose #(
    parameter integer D0 = 1, D1 = 1, D2 = 1, D3 = 1,
    parameter integer P0 = 0, P1 = 1, P2 = 2, P3 = 3
) (
    input  wire       clk, rst,
    input  wire       in_valid,
    output wire       in_ready,
    input  wire [7:0] in_data,
    output wire       out_valid,
    input  wire       out_ready,
    output reg  [7:0] out_data
);
    localparam integer N = D0 * D1 * D2 * D3;
    localparam integer S0 = D1 * D2 * D3, S1 = D2 * D3, S2 = D3, S3 = 1;     // input strides
    localparam integer O0 = (P0 == 0) ? D0 : (P0 == 1) ? D1 : (P0 == 2) ? D2 : D3;
    localparam integer O1 = (P1 == 0) ? D0 : (P1 == 1) ? D1 : (P1 == 2) ? D2 : D3;
    localparam integer O2 = (P2 == 0) ? D0 : (P2 == 1) ? D1 : (P2 == 2) ? D2 : D3;
    localparam integer O3 = (P3 == 0) ? D0 : (P3 == 1) ? D1 : (P3 == 2) ? D2 : D3;
    localparam integer ST0 = (P0 == 0) ? S0 : (P0 == 1) ? S1 : (P0 == 2) ? S2 : S3;
    localparam integer ST1 = (P1 == 0) ? S0 : (P1 == 1) ? S1 : (P1 == 2) ? S2 : S3;
    localparam integer ST2 = (P2 == 0) ? S0 : (P2 == 1) ? S1 : (P2 == 2) ? S2 : S3;
    localparam integer ST3 = (P3 == 0) ? S0 : (P3 == 1) ? S1 : (P3 == 2) ? S2 : S3;

    reg [7:0] ram [0:N-1];
    reg [7:0] rd;

    localparam LOAD = 1'b0, EMIT = 1'b1;
    reg state = LOAD;
    integer ld = 0;
    integer c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    integer b0 = 0, b1 = 0, b2 = 0, a3 = 0;            // base addresses per level, current address
    integer n0, n1, n2, n3, nb0, nb1, nb2, na3;          // next values of the walker (used when adv)
    reg rv = 1'b0;                                       // rd holds the element of the current counters
    reg ov = 1'b0;
    wire last = (c0 == O0 - 1) && (c1 == O1 - 1) && (c2 == O2 - 1) && (c3 == O3 - 1);
    wire can  = !ov || out_ready;
    wire adv  = (state == EMIT) && rv && can;
    wire we   = (state == LOAD) && in_valid;
    wire [31:0] raddr = adv ? na3 : a3;
    assign in_ready  = (state == LOAD);
    assign out_valid = ov;

    // permuted address generator: next counters and addresses
    always @* begin
        n0 = c0; n1 = c1; n2 = c2; n3 = c3; nb0 = b0; nb1 = b1; nb2 = b2; na3 = a3;
        if (c3 != O3 - 1) begin
            n3 = c3 + 1; na3 = a3 + ST3;
        end else begin
            n3 = 0;
            if (c2 != O2 - 1) begin
                n2 = c2 + 1; nb2 = b2 + ST2; na3 = b2 + ST2;
            end else begin
                n2 = 0;
                if (c1 != O1 - 1) begin
                    n1 = c1 + 1; nb1 = b1 + ST1; nb2 = b1 + ST1; na3 = b1 + ST1;
                end else begin
                    n1 = 0;
                    if (c0 != O0 - 1) begin
                        n0 = c0 + 1; nb0 = b0 + ST0; nb1 = b0 + ST0; nb2 = b0 + ST0; na3 = b0 + ST0;
                    end else begin
                        n0 = 0; nb0 = 0; nb1 = 0; nb2 = 0; na3 = 0;
                    end
                end
            end
        end
    end

    // frame buffer: inferred RAM, one write port, registered read
    always @(posedge clk) begin
        if (we) ram[ld] <= in_data;
        rd <= ram[raddr];
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= LOAD; ld <= 0; rv <= 1'b0; ov <= 1'b0;
            c0 <= 0; c1 <= 0; c2 <= 0; c3 <= 0; b0 <= 0; b1 <= 0; b2 <= 0; a3 <= 0;
        end else begin
            if (out_ready) ov <= 1'b0;
            case (state)
                LOAD: if (in_valid) begin
                    if (ld == N - 1) begin ld <= 0; state <= EMIT; end
                    else ld <= ld + 1;
                end
                EMIT: begin
                    rv <= 1'b1;                                  // first cycle: RAM read of element 0
                    if (adv) begin
                        out_data <= rd; ov <= 1'b1;
                        c0 <= n0; c1 <= n1; c2 <= n2; c3 <= n3;
                        b0 <= nb0; b1 <= nb1; b2 <= nb2; a3 <= na3;
                        if (last) begin rv <= 1'b0; state <= LOAD; end
                    end
                end
                default: state <= LOAD;
            endcase
        end
    end
endmodule
