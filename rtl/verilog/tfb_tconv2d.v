// CMSIS-NN compatible int8 transpose convolution, one MAC per cycle (gather formulation).
// Golden: golden/tfb/cmsis.py transpose_conv_s8 (arm_transpose_conv_s8). Same generics, files and behaviour
// as rtl/vhdl/tfb_tconv2d.vhd (see that file for the full description):
//   acc = bias[oc] + sum_{ky,kx,ic} (x[iy][ix][ic] + IN_OFF) * w[oc][ky][kx][ic],
//   iy = (oy + PY - ky) / SY exact and in [0, H) (same for ix), y = clamp(cmsis_requant(acc) + OUT_OFF).
//   in : H*W*CI int8 (NHWC), out: OH*OW*CO int8 (NHWC). W_FILE [oc][ky][kx][ic] int8, B/M/S_FILE CO int32.
// No divider: the phase of (oy + PY) / SY and (ox + PX) / SX is tracked by incremental counters and only taps
// of the right phase are visited. Cycles per frame: H*W*CI + sum over outputs of (T + 3) + OH*OW, with
// T = max(1, NY*NX*CI) taps (about KH*KW*CI/(SY*SX)), plus output handshake stalls.
module tfb_tconv2d #(
    parameter integer H = 1, W = 1, CI = 1, CO = 1,
    parameter integer KH = 1, KW = 1, SY = 1, SX = 1, PY = 0, PX = 0,
    parameter integer OH = 1, OW = 1,
    parameter integer IN_OFF = 0, OUT_OFF = 0, ACT_MIN = -128, ACT_MAX = 127,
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
    localparam integer NX = H * W * CI, NT = KH * KW * CI, NWT = CO * NT;
    localparam integer QY0 = PY / SY, RY0 = PY % SY;      // elaboration-time constants
    localparam integer QX0 = PX / SX, RX0 = PX % SX;

    reg signed [7:0]  wrom [0:NWT-1];
    reg signed [31:0] brom [0:CO-1];
    reg signed [31:0] mrom [0:CO-1];
    reg signed [31:0] srom [0:CO-1];
    reg signed [7:0]  xram [0:NX-1];
    initial begin
        $readmemh(W_FILE, wrom);
        $readmemh(B_FILE, brom);
        $readmemh(M_FILE, mrom);
        $readmemh(S_FILE, srom);
    end

    localparam LOAD = 3'd0, INIT = 3'd1, MAC = 3'd2, EMIT = 3'd3, RQ1 = 3'd4, RQ2 = 3'd5;   // pipelined requant
    reg [2:0] state = LOAD;
    reg signed [63:0] prod;
    integer ld = 0;
    // output position, its phase (oy + PY = qy*SY + ry, ox + PX = qx*SX + rx) and channel
    integer oy = 0, ox = 0, oc = 0;
    integer qy = QY0, ry = RY0, qx = QX0, rx = RX0;
    reg empty = 1'b0;                                     // no tap of the right phase for this position
    // tap counters: ky, kx step by SY, SX; iy, ix are the matching input coordinates
    integer ky = 0, kx = 0, ic = 0, iy = 0, ix = 0;
    reg issuing = 1'b0;
    reg t_first, t_last;
    reg s1_v = 1'b0, s1_in = 1'b0, s1_first = 1'b0, s1_last = 1'b0;
    reg signed [7:0] x_r, w_r;
    reg signed [31:0] acc, a, p;
    reg signed [9:0] xo;
    reg ov = 1'b0;
    integer xa, wa;
    reg xin;

    assign in_ready  = (state == LOAD);
    assign out_valid = ov;

    // tap addresses of the current counters (combinational, constant multipliers only)
    always @* begin
        if (!empty && iy >= 0 && iy < H && ix >= 0 && ix < W) begin
            xa = (iy * W + ix) * CI + ic; xin = 1'b1;
        end else begin
            xa = 0; xin = 1'b0;
        end
        if (!empty && ky < KH && kx < KW) wa = oc * NT + (ky * KW + kx) * CI + ic;
        else                              wa = 0;
        t_first = (ky == ry && kx == rx && ic == 0);
        t_last  = empty || (ky + SY >= KH && kx + SX >= KW && ic == CI - 1);
    end

    // input buffer: inferred single-port RAM, registered read
    always @(posedge clk) begin
        if (state == LOAD && in_valid) xram[ld] <= in_data;
        x_r <= xram[xa];
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= LOAD; ld <= 0; issuing <= 1'b0; s1_v <= 1'b0; ov <= 1'b0; empty <= 1'b0;
            oy <= 0; ox <= 0; oc <= 0; qy <= QY0; ry <= RY0; qx <= QX0; rx <= RX0;
            ky <= 0; kx <= 0; ic <= 0; iy <= 0; ix <= 0;
        end else begin
            // stage 0 -> 1: address generation and registered memory reads
            s1_in    <= xin;
            w_r      <= wrom[wa];
            s1_v     <= issuing;
            s1_first <= t_first;
            s1_last  <= t_last;

            case (state)
                LOAD: if (in_valid) begin
                    if (ld == NX - 1) begin ld <= 0; state <= INIT; end
                    else ld <= ld + 1;
                end
                INIT: begin                                  // first tap of a new output position
                    ky <= ry; kx <= rx; ic <= 0; iy <= qy; ix <= qx;
                    empty <= (ry >= KH || rx >= KW);
                    issuing <= 1'b1; state <= MAC;
                end
                MAC: begin
                    if (issuing) begin                       // advance the tap counters
                        if (t_last) begin                    // rewind for the next channel
                            ky <= ry; kx <= rx; ic <= 0; iy <= qy; ix <= qx; issuing <= 1'b0;
                        end else if (ic != CI - 1) begin
                            ic <= ic + 1;
                        end else begin
                            ic <= 0;
                            if (kx + SX < KW) begin
                                kx <= kx + SX; ix <= ix - 1;
                            end else begin
                                kx <= rx; ix <= qx; ky <= ky + SY; iy <= iy - 1;
                            end
                        end
                    end
                    if (s1_v) begin                          // stage 2: accumulate
                        xo = x_r;                            // sign-extended to 10 bits
                        p  = s1_in ? (xo + IN_OFF) * w_r : 32'sd0;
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
                        oc <= 0;
                        if (ox == OW - 1) begin
                            ox <= 0; qx <= QX0; rx <= RX0;
                            if (oy == OH - 1) begin
                                oy <= 0; qy <= QY0; ry <= RY0; state <= LOAD;
                            end else begin
                                oy <= oy + 1; state <= INIT;
                                if (ry == SY - 1) begin ry <= 0; qy <= qy + 1; end
                                else ry <= ry + 1;
                            end
                        end else begin
                            ox <= ox + 1; state <= INIT;
                            if (rx == SX - 1) begin rx <= 0; qx <= qx + 1; end
                            else rx <= rx + 1;
                        end
                    end else begin
                        oc <= oc + 1; issuing <= 1'b1; state <= MAC;
                    end
                end
                default: state <= LOAD;
            endcase
        end
    end
endmodule
