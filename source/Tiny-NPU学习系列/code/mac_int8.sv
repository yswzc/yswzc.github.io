module mac_int8 #(
    parameter DATA_W = 8,
    parameter ACC_W  = 32
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     en,
    input  logic                     clear,
    input  logic signed [DATA_W-1:0] a_in,
    input  logic signed [DATA_W-1:0] b_in,
    output logic signed [ ACC_W-1:0] acc_out
);

    logic                       en_d;
    logic                       clear_d;
    logic signed [2*DATA_W-1:0] product;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            en_d    <= 0;
            clear_d <= 0;
            product <= '0;
        end
        else begin
            en_d    <= en;
            clear_d <= clear;
            if (en) begin
                product <= a_in * b_in;
            end
        end
    end

    logic signed [ACC_W-1:0] acc_reg;
    logic signed [  ACC_W:0] acc_ext;

    assign acc_ext = {acc_reg[ACC_W-1], acc_reg} + {{ACC_W-2*DATA_W+1{product[2*DATA_W-1]}}, product};

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_reg <= '0;
        end
        else if (clear_d) begin
            acc_reg <= '0;
        end
        else if (en_d) begin
            if (acc_ext[ACC_W] != acc_ext[ACC_W-1]) begin
                if (acc_ext[ACC_W]) begin
                    acc_reg <= {1'b1, {ACC_W - 1{1'b0}}};  // Negative overflow
                end
                else begin
                    acc_reg <= {1'b0, {ACC_W - 1{1'b1}}};  // Positive oveflow
                end
            end
            else begin
                acc_reg <= acc_ext[ACC_W-1:0];
            end
        end
    end

    assign acc_out = acc_reg;


endmodule


