// =============================================================================
// rope_engine.sv - Rotary Position Embedding (RoPE) engine
// Applies rotary position embeddings to Q or K vectors in SRAM0.
// Reads sin/cos tables from SRAM1.
//
// Formula (per position p, dim pair i):
//   q_rot[2i]   = (q[2i]*cos[p,i] - q[2i+1]*sin[p,i]) >> 7
//   q_rot[2i+1] = (q[2i]*sin[p,i] + q[2i+1]*cos[p,i]) >> 7
//
// 4 cycles per dimension pair: RD_EVEN -> RD_ODD -> WR_EVEN -> WR_ODD
// Total cycles: 4 * (HEAD_DIM/2) * num_rows
// =============================================================================
import npu_pkg::*;
import fixed_pkg::*;

module rope_engine (
    input logic clk,
    input logic rst_n,

    // Command interface
    input logic cmd_valid,
    output logic cmd_ready,
    input logic [15:0] src_base,  // SRAM0: base address for input Q/K vectors
    input logic [15:0] dst_base, // SRAM0: base address for output (can be same as src for in-place)
    input logic [15:0] num_rows,  // S (sequence_length)
    input logic [15:0] head_dim,  // D (head_dim, must be even)
    input logic [15:0] pos_offset,  // starting position (0 for prefill)
    input logic [15:0] sin_base,  // SRAM1: base address for sin table
    input logic [15:0] cos_base,  // SRAM1: base address for cos table

    // SRAM0 interface for K/Q vectors
    output logic              sram_rd0_en,
    output logic [      15:0] sram_rd0_addr,
    input  logic [DATA_W-1:0] sram_rd0_data,

    // SRAM1 interface for sin/cos tables
    output logic              sram_rd1_en,
    output logic [      15:0] sram_rd1_addr,
    input  logic [DATA_W-1:0] sram_rd1_data,

    // SRAM interface for output
    output logic              sram_wr_en,
    output logic [      15:0] sram_wr_addr,
    output logic [DATA_W-1:0] sram_wr_data,

    // Status
    output logic busy,
    output logic done
);

    // Command registers
    logic [15:0] r_src_base, r_dst_base;
    logic [15:0] r_sin_base, r_cos_base;
    logic [15:0] r_num_rows, r_head_dim, r_pos_offset;
    logic [15:0] r_head_dim_half;

    // Command Capture
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_src_base      <= '0;
            r_dst_base      <= '0;
            r_sin_base      <= '0;
            r_cos_base      <= '0;
            r_num_rows      <= '0;
            r_head_dim      <= '0;
            r_pos_offset    <= '0;
            r_head_dim_half <= '0;
        end
        else if (cmd_valid && state == S_IDLE) begin
            r_src_base      <= src_base;
            r_dst_base      <= dst_base;
            r_sin_base      <= sin_base;
            r_cos_base      <= cos_base;
            r_num_rows      <= num_rows;
            r_head_dim      <= head_dim;
            r_pos_offset    <= pos_offset;
            r_head_dim_half <= head_dim >> 1;
        end
    end

    // Pairs and rows counters
    logic [15:0] r_pairs;
    logic [15:0] r_rows;
    logic last_pair, last_row;
    assign last_pair = (r_pairs == r_head_dim_half - 1);
    assign last_row  = (r_rows == r_num_rows - 1);



    // FSM definition and transitions
    typedef enum logic [2:0] {
        S_IDLE,
        S_READ_EVEN,
        S_READ_ODD,
        S_WRITE_EVEN,
        S_WRITE_ODD,
        S_DONE
    } state_t;

    state_t state, state_next;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
        end
        else begin
            state <= state_next;
        end
    end

    always_comb begin
        state_next = state;
        case (state)
            S_IDLE: if (cmd_valid) state_next = S_READ_EVEN;
            S_READ_EVEN: state_next = S_READ_ODD;
            S_READ_ODD: state_next = S_WRITE_EVEN;
            S_WRITE_EVEN: state_next = S_WRITE_ODD;
            S_WRITE_ODD: begin
                if (last_pair && last_row) begin
                    state_next = S_DONE;
                end
                else begin
                    state_next = S_READ_EVEN;
                end
            end
            S_DONE: state_next = S_IDLE;
            default: state_next = S_IDLE;
        endcase
    end

    // Pairs and rows update
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_pairs <= '0;
            r_rows  <= '0;
        end
        else if (state == S_IDLE && cmd_valid) begin
            r_pairs <= '0;
            r_rows  <= '0;
        end
        else if (state == S_WRITE_ODD && state_next == S_READ_EVEN) begin
            if (last_pair) begin
                r_pairs <= '0;
                r_rows  <= r_rows + 1'b1;
            end
            else begin
                r_pairs <= r_pairs + 1'b1;
            end
        end
    end

    // SRAM address conputation
    logic [15:0] src_even_addr, src_odd_addr;
    logic [15:0] dst_even_addr, dst_odd_addr;
    logic [15:0] sin_addr, cos_addr;
    logic [15:0] pos_idx;

    assign pos_idx       = r_pos_offset + r_rows;
    assign src_even_addr = r_src_base + r_rows * r_head_dim + (r_pairs << 1);
    assign src_odd_addr  = r_src_base + r_rows * r_head_dim + (r_pairs << 1) + 1'b1;
    assign dst_even_addr = r_dst_base + r_rows * r_head_dim + (r_pairs << 1);
    assign dst_odd_addr  = r_dst_base + r_rows * r_head_dim + (r_pairs << 1) + 1'b1;
    assign sin_addr      = r_sin_base + pos_idx * r_head_dim_half + r_pairs;
    assign cos_addr      = r_cos_base + pos_idx * r_head_dim_half + r_pairs;

    // SRAM control
    always_comb begin
        sram_rd0_en   = 0;
        sram_rd0_addr = '0;
        sram_rd1_en   = 0;
        sram_rd1_addr = '0;

        if (state == S_READ_EVEN) begin
            sram_rd0_en   = 1;
            sram_rd0_addr = src_even_addr;
            sram_rd1_en   = 1;
            sram_rd1_addr = cos_addr;
        end
        else if (state == S_READ_ODD) begin
            sram_rd0_en   = 1;
            sram_rd0_addr = src_odd_addr;
            sram_rd1_en   = 1;
            sram_rd1_addr = sin_addr;
        end
    end

    // Latch data from SRAM
    logic [DATA_W-1:0] q_even, q_odd;
    logic [DATA_W-1:0] q_sin, q_cos;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            q_even <= '0;
            q_odd  <= '0;
            q_sin  <= '0;
            q_cos  <= '0;
        end
        else if (state == S_READ_ODD) begin
            q_even <= signed'(sram_rd0_data);
            q_cos  <= signed'(sram_rd1_data);
        end
        else if (state == S_WRITE_EVEN) begin
            q_odd <= signed'(sram_rd0_data);
            q_sin <= signed'(sram_rd1_data);
        end
    end

    // Compute rotated values
    logic signed [31:0] q_rot_even, q_rot_odd;
    logic signed [DATA_W-1:0] q_rot_even_clamp, q_rot_odd_clamp;
    always_comb begin
        q_rot_even = (32'(signed'(q_even)) * 32'(signed'(q_cos))
                  - 32'(signed'(sram_rd0_data))  * 32'(signed'(sram_rd1_data)) // q_odd * q_sin q_odd and q_sin have not yet finished latching, so the data is read directly from SRAM for calculation.
        + 32'sd64) >>> 7;

        q_rot_odd  = (32'(signed'(q_even)) * 32'(signed'(q_sin))
                  + 32'(signed'(q_odd))  * 32'(signed'(q_cos))
                  + 32'sd64) >>> 7;

        if (q_rot_even > 32'sd127) q_rot_even_clamp = 8'sd127;
        else if (q_rot_even < -32'sd128) q_rot_even_clamp = -8'sd128;
        else q_rot_even_clamp = q_rot_even[7:0];

        if (q_rot_odd > 32'sd127) q_rot_odd_clamp = 8'sd127;
        else if (q_rot_odd < -32'sd128) q_rot_odd_clamp = -8'sd128;
        else q_rot_odd_clamp = q_rot_odd[7:0];
    end

    // SRAM write control
    assign sram_wr_en   = (state == S_WRITE_EVEN) || (state == S_WRITE_ODD);
    assign sram_wr_addr = (state == S_WRITE_EVEN) ? dst_even_addr : dst_odd_addr;
    assign sram_wr_data = (state == S_WRITE_EVEN) ? q_rot_even_clamp : q_rot_odd_clamp;

    // Status
    assign busy         = (state != S_IDLE);
    assign done         = (state == S_DONE);
    assign cmd_ready    = (state == S_IDLE);


endmodule
