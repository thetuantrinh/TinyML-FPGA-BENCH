// CMSIS-NN compatible int8 concatenation of two 4-D NHWC tensors along AXIS (arm_concatenation_s8_{w,z,y,x}).
// Golden: golden/tfb/cmsis.py concatenation_s8([A, B], AXIS). Same generics and behaviour as
// rtl/vhdl/tfb_concat.vhd (see that file for the full description):
//   in : all of A (dims A0..A3, row-major) then all of B (B_AX along AXIS) per frame; out: concatenation, row-major.
//   A block 0 and every B block pass straight through; A blocks 1..OUTER-1 are buffered in an inferred RAM.
// Cycles per frame: 2*NA + NB - IA (NA = A0*A1*A2*A3, NB = OUTER*IB), without stalls.
module tfb_concat #(
    parameter integer A0 = 1, A1 = 1, A2 = 1, A3 = 1,
    parameter integer B_AX = 1,
    parameter integer AXIS = 3
) (
    input  wire       clk, rst,
    input  wire       in_valid,
    output wire       in_ready,
    input  wire [7:0] in_data,
    output wire       out_valid,
    input  wire       out_ready,
    output reg  [7:0] out_data
);
    localparam integer OUTER = (AXIS > 0 ? A0 : 1) * (AXIS > 1 ? A1 : 1) * (AXIS > 2 ? A2 : 1);
    localparam integer INNER = (AXIS < 1 ? A1 : 1) * (AXIS < 2 ? A2 : 1) * (AXIS < 3 ? A3 : 1);
    localparam integer AAX   = (AXIS == 0) ? A0 : (AXIS == 1) ? A1 : (AXIS == 2) ? A2 : A3;
    localparam integer IA    = AAX * INNER;
    localparam integer IB    = B_AX * INNER;
    localparam integer NA    = OUTER * IA;
    localparam integer NR    = (NA - IA > 1) ? NA - IA : 1;          // buffered values (RAM depth)

    reg [7:0] ram [0:NR-1];
    reg [7:0] rd;

    localparam PA = 2'd0, PB = 2'd1, RDA = 2'd2;
    reg [1:0] state = PA;
    integer acnt = 0;                 // A beat counter in PA
    integer bcnt = 0;                 // B block beat counter
    integer rcnt = 0;                 // A block read counter
    integer blk  = 0;                 // current B block
    integer wa   = 0;                 // RAM write pointer
    integer rp   = 0;                 // RAM read pointer
    reg ov = 1'b0;
    wire can   = !ov || out_ready;
    wire store = (state == PA) && (acnt >= IA);                         // A beat goes to the RAM
    wire pass  = ((state == PA) && (acnt < IA)) || (state == PB);       // beat goes to the output
    wire rdy   = store || (pass && can);
    wire adv   = (state == RDA) && can;                                 // RAM value goes to the output
    wire [31:0] nrp   = (rp == NR - 1) ? 0 : rp + 1;
    wire [31:0] raddr = adv ? nrp : rp;
    assign in_ready  = rdy;
    assign out_valid = ov;

    // buffer of A blocks 1..OUTER-1: inferred RAM, one write port, registered read
    always @(posedge clk) begin
        if (store && in_valid) ram[wa] <= in_data;
        rd <= ram[raddr];
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= PA; acnt <= 0; bcnt <= 0; rcnt <= 0; blk <= 0; wa <= 0; rp <= 0; ov <= 1'b0;
        end else begin
            if (out_ready) ov <= 1'b0;
            if (pass && can && in_valid) begin
                out_data <= in_data; ov <= 1'b1;
            end else if (adv) begin
                out_data <= rd; ov <= 1'b1;
            end
            case (state)
                PA: if (rdy && in_valid) begin
                    if (store) begin
                        if (wa == NR - 1) wa <= 0;
                        else wa <= wa + 1;
                    end
                    if (acnt == NA - 1) begin acnt <= 0; state <= PB; end
                    else acnt <= acnt + 1;
                end
                PB: if (rdy && in_valid) begin
                    if (bcnt == IB - 1) begin
                        bcnt <= 0;
                        if (blk == OUTER - 1) begin blk <= 0; state <= PA; end
                        else begin blk <= blk + 1; state <= RDA; end
                    end else bcnt <= bcnt + 1;
                end
                RDA: if (adv) begin
                    rp <= nrp;
                    if (rcnt == IA - 1) begin rcnt <= 0; state <= PB; end
                    else rcnt <= rcnt + 1;
                end
                default: state <= PA;
            endcase
        end
    end
endmodule
