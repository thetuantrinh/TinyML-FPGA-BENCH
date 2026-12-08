// Stream fork: one input stream to two consumers; see rtl/vhdl/tfb_fork.vhd.
module tfb_fork #(parameter integer WIDTH = 8) (
    input  wire             clk, rst,
    input  wire             in_valid,
    output wire             in_ready,
    input  wire [WIDTH-1:0] in_data,
    output wire             a_valid,
    input  wire             a_ready,
    output wire [WIDTH-1:0] a_data,
    output wire             b_valid,
    input  wire             b_ready,
    output wire [WIDTH-1:0] b_data
);
    reg da = 1'b0, db = 1'b0;
    assign a_valid  = in_valid && !da;
    assign b_valid  = in_valid && !db;
    assign a_data   = in_data;
    assign b_data   = in_data;
    assign in_ready = (da || a_ready) && (db || b_ready);
    wire go = in_valid && in_ready;
    always @(posedge clk) begin
        if (rst || go) begin da <= 1'b0; db <= 1'b0; end
        else begin
            if (in_valid && a_ready) da <= 1'b1;
            if (in_valid && b_ready) db <= 1'b1;
        end
    end
endmodule
