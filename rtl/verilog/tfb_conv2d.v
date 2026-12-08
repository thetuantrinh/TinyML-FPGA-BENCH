// CMSIS-NN compatible int8 convolution engine, one MAC per cycle. Golden: golden/tfb/cmsis.py conv_s8.
// Same generics, files and behaviour as rtl/vhdl/tfb_conv2d.vhd (see that file for the full description):
// conv2d / conv1d / 1x1 / grouped / depthwise (GROUPS = CI) / fully connected (H = W = KH = KW = 1).
// LINEBUF = 1 keeps only min((KH-1)*DY+1, H) input rows in a circular row buffer (see the VHDL file).
module tfb_conv2d #(
    parameter integer H = 1, W = 1, CI = 1, CO = 1,
    parameter integer KH = 1, KW = 1, SY = 1, SX = 1, PY = 0, PX = 0, DY = 1, DX = 1,
    parameter integer GROUPS = 1, OH = 1, OW = 1,
    parameter integer IN_OFF = 0, FILT_OFF = 0, OUT_OFF = 0, ACT_MIN = -128, ACT_MAX = 127,
    parameter integer LINEBUF = 0,
    parameter W_FILE = "weights.mem", parameter B_FILE = "bias.mem",
    parameter M_FILE = "mult.mem", parameter S_FILE = "shift.mem"
) (
    input  wire              clk, rst,
    input  wire              in_valid,
    output wire              in_ready,
    input  wire        [7:0] in_data,
    output wire              out_valid,
    input  wire              out_ready,
    output reg         [7:0] out_data
);
    `include "tfb_func.vh"
    localparam integer CG = CI / GROUPS, CPG = CO / GROUPS;
    localparam integer NX = H * W * CI, NT = KH * KW * CG, NWT = CO * NT;
    localparam integer KHE = (KH - 1) * DY + 1;                        // effective kernel height
    localparam integer R = (LINEBUF == 0 || KHE >= H) ? H : KHE;       // buffered input rows
    localparam integer RW = W * CI, NXB = R * RW;
    // input rows that must have arrived before output row o can be computed
    function integer need(input integer o);
        integer hi;
        begin
            hi = o * SY - PY + KHE - 1;
            if (LINEBUF == 0 || hi >= H - 1) need = H;
            else if (hi < 0) need = 0;
            else need = hi + 1;
        end
    endfunction

    reg signed [7:0]  wrom [0:NWT-1];
    reg signed [31:0] brom [0:CO-1];
    reg signed [31:0] mrom [0:CO-1];
    reg signed [31:0] srom [0:CO-1];
    reg signed [7:0]  xram [0:NXB-1];
    initial begin
        $readmemh(W_FILE, wrom);
        $readmemh(B_FILE, brom);
        $readmemh(M_FILE, mrom);
        $readmemh(S_FILE, srom);
    end

    localparam LOAD = 3'd0, MAC = 3'd1, EMIT = 3'd2, RQ1 = 3'd3, RQ2 = 3'd4;   // RQ1/RQ2: pipelined requant
    reg [2:0] state = LOAD;
    reg signed [63:0] prod;
    integer ld = 0, oy = 0, ox = 0, oc = 0, ky = 0, kx = 0, c = 0, wa = 0;
    integer nr = 0, slot = 0;                    // input rows received in this frame, slot of the next row
    reg drain = 1'b0;                            // all outputs done, consuming unused rows
    reg issuing = 1'b0;
    reg s1_v = 1'b0, s1_in = 1'b0, s1_first = 1'b0, s1_last = 1'b0;
    reg signed [7:0] x_r, w_r;
    reg signed [31:0] acc, a, p;
    reg signed [9:0] xo, wo;
    reg ov = 1'b0;
    integer iy, ix, row, xa;
    reg xin;

    assign in_ready  = (state == LOAD);
    assign out_valid = ov;

    // tap address of the current counters (combinational)
    always @* begin
        iy = oy * SY - PY + ky * DY;
        ix = ox * SX - PX + kx * DX;
        row = (LINEBUF == 0) ? iy : iy % R;
        if (iy >= 0 && iy < H && ix >= 0 && ix < W) begin
            xa = (row * W + ix) * CI + (oc / CPG) * CG + c; xin = 1'b1;
        end else begin
            xa = 0; xin = 1'b0;
        end
    end

    // input buffer: inferred single-port RAM, registered read
    always @(posedge clk) begin
        if (state == LOAD && in_valid) xram[slot * RW + ld] <= in_data;
        x_r <= xram[xa];
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= LOAD; ld <= 0; nr <= 0; slot <= 0; drain <= 1'b0; issuing <= 1'b0; s1_v <= 1'b0; ov <= 1'b0;
            oy <= 0; ox <= 0; oc <= 0; ky <= 0; kx <= 0; c <= 0; wa <= 0;
        end else begin
            // stage 0 -> 1: address generation and registered memory reads
            s1_in    <= xin;
            w_r      <= wrom[wa];
            s1_v     <= issuing;
            s1_first <= (ky == 0 && kx == 0 && c == 0);
            s1_last  <= (ky == KH - 1 && kx == KW - 1 && c == CG - 1);

            case (state)
                LOAD: if (in_valid) begin
                    if (ld == RW - 1) begin                  // an input row is complete
                        ld <= 0;
                        slot <= (slot == R - 1) ? 0 : slot + 1;
                        if (drain) begin
                            if (nr + 1 == H) begin nr <= 0; slot <= 0; drain <= 1'b0; end   // next frame
                            else nr <= nr + 1;
                        end else if (nr + 1 >= need(oy)) begin
                            nr <= nr + 1; issuing <= 1'b1; state <= MAC;
                        end else nr <= nr + 1;
                    end else ld <= ld + 1;
                end
                MAC: begin
                    if (issuing) begin                       // advance the tap counters
                        if (wa != NWT - 1) wa <= wa + 1;
                        if (c == CG - 1) begin
                            c <= 0;
                            if (kx == KW - 1) begin
                                kx <= 0;
                                if (ky == KH - 1) begin ky <= 0; issuing <= 1'b0; end
                                else ky <= ky + 1;
                            end else kx <= kx + 1;
                        end else c <= c + 1;
                    end
                    if (s1_v) begin                          // stage 2: accumulate
                        xo = x_r; wo = w_r;
                        p  = s1_in ? (xo + IN_OFF) * (wo + FILT_OFF) : 32'sd0;
                        a  = (s1_first ? brom[oc] : acc) + p;
                        acc <= a;
                        if (s1_last) state <= RQ1;
                    end
                end
                RQ1: begin prod <= tfb_rq_mul(acc, mrom[oc], srom[oc]); state <= RQ2; end
                RQ2: begin
                    out_data <= tfb_rq_fin(prod, srom[oc], OUT_OFF, ACT_MIN, ACT_MAX);
                    ov <= 1'b1; state <= EMIT;
                end
                EMIT: if (out_ready) begin
                    ov <= 1'b0;
                    if (oc == CO - 1) begin
                        oc <= 0; wa <= 0;
                        if (ox == OW - 1) begin
                            ox <= 0;
                            if (oy == OH - 1) begin
                                oy <= 0; state <= LOAD;
                                if (nr == H) begin nr <= 0; slot <= 0; end   // every row was read: next frame
                                else drain <= 1'b1;                          // skip the rows no output needs
                            end else if (nr >= need(oy + 1)) begin oy <= oy + 1; issuing <= 1'b1; state <= MAC; end
                            else begin oy <= oy + 1; state <= LOAD; end
                        end else begin ox <= ox + 1; issuing <= 1'b1; state <= MAC; end
                    end else begin oc <= oc + 1; issuing <= 1'b1; state <= MAC; end
                end
                default: state <= LOAD;
            endcase
        end
    end
endmodule
