module pe #(
    parameter int DATA_W = 8,
    parameter int ACC_W  = 32
) (
    input  logic                       clk,
    input  logic                       rst_n,
    input  logic                       clear_acc,
    input  logic                       en,
    input  logic                       dtype,       // FP16:1, INT8:0
    // INT8 data input from up and left
    input  logic signed [  DATA_W-1:0] dina_int8,
    input  logic signed [  DATA_W-1:0] dinb_int8,
    // INT8 data output from down and right
    output logic signed [  DATA_W-1:0] douta_int8,
    output logic signed [  DATA_W-1:0] doutb_int8,
    // FP16 data input from up and left
    input  logic signed [2*DATA_W-1:0] dina_fp16,
    input  logic signed [2*DATA_W-1:0] dinb_fp16,
    // FP16 data output from down and right
    output logic signed [2*DATA_W-1:0] douta_fp16,
    output logic signed [2*DATA_W-1:0] doutb_fp16,
    // MAC result
    output logic signed [   ACC_W-1:0] acc_result
);

    logic signed [ACC_W-1:0] acc_result_int8, acc_result_fp16;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            douta_int8 <= '0;
            doutb_int8 <= '0;
        end
        else if (en) begin
            douta_int8 <= dina_int8;
            doutb_int8 <= dinb_int8;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            douta_fp16 <= '0;
            doutb_fp16 <= '0;
        end
        else if (en) begin
            douta_fp16 <= dina_fp16;
            doutb_fp16 <= dinb_fp16;
        end
    end

    mac_int8 #(
        .DATA_W(DATA_W),
        .ACC_W (ACC_W)
    ) u_mac_int8 (
        .clk    (clk),
        .rst_n  (rst_n),
        .en     (en & !dtype),
        .clear  (clear_acc),
        .a_in   (dina_int8),
        .b_in   (dinb_int8),
        .acc_out(acc_result_int8)
    );

    mac_fp16 #(
        .DATA_W(16),
        .ACC_W (ACC_W)
    ) u_mac_fp16 (
        .clk    (clk),
        .rst_n  (rst_n),
        .en     (en & dtype),
        .clear  (clear_acc),
        .a_in   (dina_fp16),
        .b_in   (dinb_fp16),
        .acc_out(acc_result_fp16)
    );

    assign acc_result = dtype ? acc_result_fp16 : acc_result_int8;

endmodule
