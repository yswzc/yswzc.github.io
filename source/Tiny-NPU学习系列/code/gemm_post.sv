module gemm_post
    import npu_pkg::*;
    import isa_pkg::*;
    import fp16_utils_pkg::*;
#(
    parameter ARRAY_M = 16,
    parameter ARRAY_N = 16,
    parameter DATA_W  = 8,
    parameter ACC_W   = 32
) (
    input logic clk,
    input logic rst_n,

    input  logic       cmd_valid,
    output logic       cmd_ready,
    input  logic [7:0] flags,
    input  logic [7:0] scale,
    input  logic [7:0] shift,
    input  logic       dtype,

    // Read from ACC SRAM
    output logic                    acc_rd_en,
    output logic        [     15:0] acc_rd_addr,
    input  logic signed [ACC_W-1:0] acc_rd_data,
    input  logic                    acc_rd_valid,

    //
    input logic signed [7:0] bias_data,

    // Write to dst SRAM
    output logic                     res_wr_en,
    output logic        [      15:0] res_wr_addr,
    output logic signed [DATA_W-1:0] res_wr_data,

    // Status
    output logic busy,
    output logic done
);

    logic [15:0] elem_cnt, total_elem;
    logic bias_en, relu_en, requantize_en;
    logic [15:0] r_src_addr, r_dst_addr;
    logic                     r_dtype;

    logic signed [DATA_W-1:0] result;
    logic signed [ ACC_W-1:0] acc_value;
    logic signed [ ACC_W-1:0] biased;

    typedef enum logic [2:0] {
        S_IDLE,
        S_READ,
        S_WAIT,
        S_PROCESS,
        S_WRITE,
        S_DONE
    } s_state;

    s_state state, state_next;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
        end
        else begin
            state <= state_next;
        end
    end

    always_comb begin
        state_next  = state;
        acc_rd_en   = '0;
        acc_rd_addr = '0;
        res_wr_en   = '0;
        res_wr_addr = '0;
        res_wr_data = '0;
        busy        = (state != S_IDLE);
        done        = 0;
        cmd_ready   = '0;

        case (state)
            S_IDLE: begin
                busy      = 0;
                cmd_ready = 1'b1;
                if (cmd_valid) state_next = S_READ;
            end
            S_READ: begin
                acc_rd_en   = 1'b1;
                acc_rd_addr = r_src_addr + elem_cnt;
                state_next  = S_WAIT;
            end
            S_WAIT: begin
                if (acc_rd_valid) begin
                    state_next = S_PROCESS;
                end
            end
            S_PROCESS: begin
                state_next = S_WRITE;
            end
            S_WRITE: begin
                res_wr_en   = 1'b1;
                res_wr_addr = r_dst_addr + elem_cnt;
                res_wr_data = result;
                if (elem_cnt == total_elem - 1) begin
                    state_next = S_DONE;
                end
                else begin
                    state_next = S_READ;
                end
            end
            S_DONE: begin
                done       = 1'b1;
                state_next = S_IDLE;
            end
            default: begin
                state_next = S_IDLE;
            end
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            elem_cnt      <= '0;
            total_elem    <= '0;
            r_src_addr    <= '0;
            r_dst_addr    <= '0;
            acc_value     <= '0;
            result        <= '0;
            bias_en       <= '0;
            relu_en       <= '0;
            requantize_en <= '0;
            r_dtype       <= '0;
        end
        else begin
            case (state)
                S_IDLE: begin
                    elem_cnt      <= '0;
                    total_elem    <= ARRAY_M * ARRAY_N;
                    r_src_addr    <= '0;
                    r_dst_addr    <= '0;
                    acc_value     <= '0;
                    result        <= '0;
                    bias_en       <= flags[FLAG_BIAS_EN];
                    relu_en       <= flags[FLAG_RELU];
                    requantize_en <= flags[FLAG_REQUANT];
                    r_dtype       <= dtype;
                end
                S_WAIT: begin
                    if (acc_rd_valid) begin
                        acc_value <= acc_rd_data;
                    end
                end
                S_PROCESS: begin
                    if (r_dtype) begin
                        logic [15:0] fp16_tmp;
                        fp16_tmp = fp32_to_fp16(acc_value);
                        result <= signed'(fp16_tmp[7:0]);
                    end
                    else begin
                        // INT8 path: bias add + requantize
                        if (relu_en && temp_result < 0) begin
                            result <= '0;
                        end
                        else begin
                            result <= temp_result;
                        end
                    end
                end
                S_WRITE: begin
                    elem_cnt <= elem_cnt + 1;
                end
                default: ;
            endcase
        end
    end

    logic signed [DATA_W-1:0] temp_result;
    always_comb begin
        biased = bias_en ? sat_add_i32(acc_value, 32'(bias_data)) : acc_value;
        if (requantize_en) begin
            temp_result = requantize(biased, scale, shift);
        end
        else begin
            temp_result = saturate_i8(biased);
        end
    end

endmodule
