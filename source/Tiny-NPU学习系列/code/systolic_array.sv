module systolic_array #(
    DATA_W = 8,
    ACC_W = 32,
    M = 16,
    N = 16,
    PIPE_STAGE = 32
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     en,
    input  logic                     clear_acc,
    input  logic                     dtype,
    // INT8 input
    input  logic signed [DATA_W-1:0] a_col     [M],
    input  logic signed [DATA_W-1:0] b_row     [N],
    // FP16 input
    input  logic signed [      15:0] a_col_fp16[M],
    input  logic signed [      15:0] b_row_fp16[N],
    // result
    output logic signed [ ACC_W-1:0] acc_out   [M][N],
    // status
    output logic                     acc_valid
);
    // Pipeline for next element
    logic signed [DATA_W-1:0] a_pipe_int8[  M][  N];
    logic signed [DATA_W-1:0] b_pipe_int8[  M][  N];
    logic signed [      15:0] a_pipe_fp16[  M][  N];
    logic signed [      15:0] b_pipe_fp16[  M][  N];

    // wire for element
    logic signed [DATA_W-1:0] a_wire_int8[  M][N+1];
    logic signed [DATA_W-1:0] b_wire_int8[M+1][  N];
    logic signed [      15:0] a_wire_fp16[  M][N+1];
    logic signed [      15:0] b_wire_fp16[M+1][  N];

    // result for each PE
    logic signed [ ACC_W-1:0] acc_result [  M][  N];

    // Initialize
    genvar gr, gc;
    generate
        for (gr = 0; gr < M; gr++) begin
            assign a_wire_int8[gr][0] = a_col[gr];
            assign a_wire_fp16[gr][0] = a_col_fp16[gr];
        end
        for (gc = 0; gc < N; gc++) begin
            assign b_wire_int8[0][gc] = b_row[gc];
            assign b_wire_fp16[0][gc] = b_row_fp16[gc];
        end
    endgenerate

    // PE input update and register
    generate
        for (gr = 0; gr < M; gr++) begin
            for (gc = 0; gc < N; gc++) begin
                if ((gc != 0) && (gc % PIPE_STAGE == 0)) begin
                    always_ff @(posedge clk or negedge rst_n) begin
                        if (!rst_n) begin
                            a_pipe_int8[gr][gc] <= '0;
                            a_pipe_fp16[gr][gc] <= '0;
                        end
                        else if (en) begin
                            a_pipe_int8[gr][gc] <= a_wire_int8[gr][gc];
                            a_pipe_fp16[gr][gc] <= a_wire_fp16[gr][gc];
                        end
                    end
                end
                else begin
                    assign a_pipe_int8[gr][gc] = a_wire_int8[gr][gc];
                    assign a_pipe_fp16[gr][gc] = a_wire_fp16[gr][gc];
                end
            end
        end
    endgenerate

    generate
        for (gr = 0; gr < M; gr++) begin
            for (gc = 0; gc < N; gc++) begin
                if ((gr != 0) && (gr % PIPE_STAGE == 0)) begin
                    always_ff @(posedge clk or negedge rst_n) begin
                        if (!rst_n) begin
                            b_pipe_int8[gr][gc] <= '0;
                            b_pipe_fp16[gr][gc] <= '0;
                        end
                        else if (en) begin
                            b_pipe_int8[gr][gc] <= b_wire_int8[gr][gc];
                            b_pipe_fp16[gr][gc] <= b_wire_fp16[gr][gc];
                        end
                    end
                end
                else begin
                    assign b_pipe_int8[gr][gc] = b_wire_int8[gr][gc];
                    assign b_pipe_fp16[gr][gc] = b_wire_fp16[gr][gc];
                end
            end
        end
    endgenerate

    // generate systolic array
    generate
        for (gr = 0; gr < M; gr++) begin
            for (gc = 0; gc < N; gc++) begin
                pe #(
                    .DATA_W(DATA_W),
                    .ACC_W (ACC_W)
                ) pe_inst (
                    .clk       (clk),
                    .rst_n     (rst_n),
                    .en        (en),
                    .clear_acc (clear_acc),
                    .dtype     (dtype),
                    .dina_int8 (a_pipe_int8[gr][gc]),
                    .dinb_int8 (b_pipe_int8[gr][gc]),
                    .douta_int8(a_wire_int8[gr][gc+1]),
                    .doutb_int8(b_wire_int8[gr+1][gc]),
                    .dina_fp16 (a_pipe_fp16[gr][gc]),
                    .dinb_fp16 (b_pipe_fp16[gr][gc]),
                    .douta_fp16(a_wire_fp16[gr][gc+1]),
                    .doutb_fp16(b_wire_fp16[gr+1][gc]),
                    .acc_result(acc_result[gr][gc])
                );
            end
        end
    endgenerate

    // acc_result -> acc_out
    generate
        for (gr = 0; gr < M; gr++) begin
            for (gc = 0; gc < N; gc++) begin
                assign acc_out[gr][gc] = acc_result[gr][gc];
            end
        end
    endgenerate

    localparam int NUM_A_PIPES = (N > 1) ? ((N - 1) / PIPE_STAGE) : 0;
    localparam int NUM_B_PIPES = (M > 1) ? ((M - 1) / PIPE_STAGE) : 0;
    localparam int DRAIN_LATENCY = M + N + NUM_A_PIPES + NUM_B_PIPES;
    localparam int CNT_W = $clog2(DRAIN_LATENCY + 1);
    logic [CNT_W-1:0] valid_cnt;
    localparam [CNT_W-1:0] DRAIN_CNT = CNT_W'(DRAIN_LATENCY);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_cnt <= 0;
            acc_valid <= 0;
        end
        else if (clear_acc) begin
            valid_cnt <= 0;
            acc_valid <= 0;
        end
        else if (en) begin
            if (valid_cnt < DRAIN_CNT) begin
                valid_cnt <= valid_cnt + 1;
            end
            else begin
                acc_valid <= 1'b1;
            end
        end
    end

endmodule
