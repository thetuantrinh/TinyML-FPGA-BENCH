// On-device learning: EMA prototype classifier. Golden: golden/tfb/learning.py EmaPrototypeClassifier
//   in : op (1 learn, 0 infer), label, D int8 features packed (feature i in bits 8i+7..8i)
//   out: class and L1 distance (learn: label, 0; no learned class: 0, all ones)
module tfb_ncm #(
    parameter integer C = 4, parameter integer D = 16, parameter integer K = 3, parameter integer F = 4,
    parameter integer P_BITS = 16, parameter integer D_BITS = 24, parameter integer LB = 2  // LB = clog2(C)
) (
    input  wire                 clk, rst,
    input  wire                 in_valid,
    output wire                 in_ready,
    input  wire                 in_op,
    input  wire [LB-1:0]        in_label,
    input  wire [8*D-1:0]       in_data,
    output wire                 out_valid,
    input  wire                 out_ready,
    output reg  [LB-1:0]        out_class,
    output reg  [D_BITS-1:0]    out_dist
);
    reg signed [P_BITS-1:0] ram [0:C*D-1];
    reg signed [P_BITS-1:0] rd, wd;
    integer addr = 0, waddr = 0;
    reg we = 1'b0;
    always @(posedge clk) begin
        if (we) ram[waddr] <= wd;
        rd <= ram[addr];
    end

    localparam IDLE = 3'd0, LEARN_RD = 3'd1, LEARN_WR = 3'd2, INFER_RD = 3'd3, INFER_ACC = 3'd4, EMIT = 3'd5;
    reg [2:0] state = IDLE;
    reg [8*D-1:0] x;
    integer c = 0, i = 0, best = 0;
    reg [C-1:0] valid = 0;
    reg [D_BITS-1:0] dacc, bd, tot;
    reg signed [P_BITS:0] diff, absd;
    reg signed [P_BITS-1:0] xv;
    reg ov = 1'b0;

    function signed [P_BITS-1:0] xf;            // x_i << F
        input [8*D-1:0] xv;
        input integer idx;
        reg signed [P_BITS-1:0] e;
        begin
            e = $signed(xv[8*idx +: 8]);
            xf = e <<< F;
        end
    endfunction

    assign in_ready  = (state == IDLE);
    assign out_valid = ov;

    always @(posedge clk) begin
        we <= 1'b0;
        if (rst) begin
            state <= IDLE; ov <= 1'b0; valid <= 0;
        end else case (state)
            IDLE: if (in_valid) begin
                x <= in_data; i <= 0;
                if (in_op) begin
                    c <= in_label; addr <= in_label * D; state <= LEARN_RD;
                end else begin
                    c <= 0; addr <= 0; dacc <= 0; best <= 0; bd <= {D_BITS{1'b1}}; state <= INFER_RD;
                end
            end
            LEARN_RD: state <= LEARN_WR;
            LEARN_WR: begin
                wd <= valid[c] ? rd + ((xf(x, i) - rd) >>> K) : xf(x, i);
                we <= 1'b1; waddr <= addr;
                if (i == D - 1) begin
                    valid[c] <= 1'b1; out_class <= c; out_dist <= 0; ov <= 1'b1; state <= EMIT;
                end else begin
                    i <= i + 1; addr <= addr + 1; state <= LEARN_RD;
                end
            end
            INFER_RD: begin
                if (!valid[c]) begin
                    if (c == C - 1) begin
                        out_class <= best; out_dist <= bd; ov <= 1'b1; state <= EMIT;
                    end else begin
                        c <= c + 1; addr <= (c + 1) * D; i <= 0;
                    end
                end else state <= INFER_ACC;
            end
            INFER_ACC: begin
                xv   = xf(x, i);
                diff = xv - rd;                          // signed, sign-extended to P_BITS+1
                absd = (diff < 0) ? -diff : diff;        // evaluated in the signed P_BITS+1 context
                tot  = dacc + absd;                      // absd >= 0, so zero extension is exact
                if (i == D - 1) begin
                    dacc <= 0;
                    if (tot < bd) begin bd <= tot; best <= c; end
                    if (c == C - 1) begin
                        out_class <= (tot < bd) ? c : best;
                        out_dist  <= (tot < bd) ? tot : bd;
                        ov <= 1'b1; state <= EMIT;
                    end else begin
                        c <= c + 1; addr <= (c + 1) * D; i <= 0; state <= INFER_RD;
                    end
                end else begin
                    dacc <= tot; i <= i + 1; addr <= addr + 1; state <= INFER_RD;
                end
            end
            EMIT: if (out_ready) begin ov <= 1'b0; state <= IDLE; end
            default: state <= IDLE;
        endcase
    end
endmodule
