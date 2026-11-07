// =============================================================================
// rmsnorm_engine.sv - RMSNorm over hidden dimension (2-pass)
// Pass 1: Stream input to accumulate sum(x^2), divide by N -> E[x^2]
// Compute inv_rms = rsqrt(E[x^2])
// Pass 2: Re-read input + gamma, apply: out[i] = (x[i] * gamma[i]) * inv_rms >> 16
//         Clamped to int8
// =============================================================================

import npu_pkg::*;
import fixed_pkg::*;

module rmsnorm_engine(
    input logic clk,
    input logic rst_n,

    input logic cmd_valid,
    output logic cmd_ready,
    input logic [15:0] length,
    input logic [15:0] src_base,
    input logic [15:0] dst_base,
    input logic [15:0] gamma_base,

    output logic sram0_rd_en,
    output logic [15:0] sram0_rd_addr,
    input logic [DATA_W-1:0] sram0_rd_data,

    output logic sram1_rd_en,
    output logic [15:0] sram1_rd_addr,
    input logic [DATA_W-1:0] sram1_rd_data,

    output logic sram_wr_en,
    output logic [15:0] sram_wr_addr,
    output logic [DATA_W-1:0] sram_wr_data,

    output logic busy,
    output logic done
);

  logic [15:0] r_idx;
  logic [15:0] r_length, r_src_base, r_dst_base, r_gamma_base;

  logic [31:0] r_sum_sq;       // running sum of x^2 (unsigned, max 128^2 * 64 = 1048576)
  logic [31:0] r_rms_val;      // E[x^2] = sum_sq / N

  // Division: simple restoring divider
  logic [5:0]  div_count;
  logic [47:0] div_remainder_sub;
  logic [47:0] r_div_dividend;
  logic [47:0] div_dividend;
  logic [47:0] div_remainder;
  logic [47:0] div_quotient;

  // RSQRT LUT
  logic [7:0]  rsqrt_addr;
  logic [15:0] rsqrt_data;
  logic [15:0] r_inv_rms;      // Q0.16 from rsqrt LUT

  // Pipeline registers for pass 2
  logic signed [7:0]  p_input;       // latched input value
  logic signed [7:0]  p_gamma;       // latched gamma value

  rsqrt_lut u_rsqrt_lut (
    .clk(clk),
    .addr(rsqrt_addr),
    .data_out(rsqrt_data)
  );

  // FSM Define
  typedef enum logic[3:0] {
    S_IDLE,
    S_P1_READ,
    S_P1_ACCUM,
    S_P1_DIVIDE,
    S_RSQRT,
    S_RSQRT_LATCH,
    S_P2_READ,
    S_P2_CAPTURE,
    S_P2_NORM,
    S_DONE
  } state_t;
  state_t state, state_next;

  // FSM Transmition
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
    case(state) 
        S_IDLE: if (cmd_valid) state_next = S_P1_READ;
        S_P1_READ: state_next = S_P1_ACCUM;
        S_P1_ACCUM: begin
            if (r_idx == r_length - 1) begin
                state_next = S_P1_DIVIDE;
            end
            else begin
                state_next = S_P1_READ;
            end
        end
        S_P1_DIVIDE: if (div_count == 0) state_next = S_RSQRT;
        S_RSQRT: state_next = S_RSQRT_LATCH;
        S_RSQRT_LATCH: state_next = S_P2_READ;
        S_P2_READ: state_next = S_P2_CAPTURE;
        S_P2_CAPTURE: state_next = S_P2_NORM;
        S_P2_NORM: begin
            if (r_idx == r_length - 1) begin
                state_next = S_DONE;
            end
            else begin
                state_next = S_P2_READ;
            end
        end
        S_DONE: state_next = S_IDLE;
        default: state_next = S_IDLE;
    endcase
  end

  // Command Capture
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        r_length <= '0;
        r_src_base <= '0;
        r_dst_base <= '0;
        r_gamma_base <= '0;
    end else if (state == S_IDLE && cmd_valid) begin
        r_length <= length;
        r_src_base <= src_base;
        r_dst_base <= dst_base;
        r_gamma_base <= gamma_base;
    end
  end

  // r_idx update
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        r_idx <= '0;
    end
    else if (state == S_IDLE && cmd_valid) begin
        r_idx <= '0;
    end
    else if (state == S_P1_ACCUM && state_next == S_P1_READ) begin
        r_idx <= r_idx + 1'b1;
    end
    else if (state == S_RSQRT_LATCH && state_next == S_P2_READ) begin
        r_idx <= '0;
    end
    else if (state == S_P2_NORM && state_next == S_P2_READ) begin
        r_idx <= r_idx + 1'b1;
    end
  end

  // compute x*x
  logic signed [7:0] x_signed;
  logic [15:0] sq_val;
  assign x_signed = sram0_rd_data;
  assign sq_val = x_signed * x_signed;

  // compute ACCUM
  always_ff @(posedge clk or negedge rst_n)begin
    if (!rst_n) begin
        r_sum_sq <= '0;
    end
    else if (state == S_IDLE && cmd_valid) begin
        r_sum_sq <= '0;
    end
    else if (state == S_P1_ACCUM) begin
        r_sum_sq <= r_sum_sq + 32'(sq_val);
    end
  end

  // Compute Divide
  always_comb begin
    // Initialize division: sum_sq << 8 to get Q8.8 result alignment
    r_div_dividend = 48'(r_sum_sq + 32'(sq_val)) << 8;
    div_remainder_sub = div_remainder - 48'(r_length);
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        div_count <= 6'd48;
        div_remainder <= '0;
        div_quotient <= 0;
    end
    else if (state == S_P1_ACCUM && state_next == S_P1_DIVIDE) begin
        div_count <= 6'd48;
        div_dividend <= r_div_dividend;
        div_remainder <= {47'(0), r_div_dividend[47]};
        div_quotient <= '0;
    end
    else if (state == S_P1_DIVIDE && div_count > 0) begin
        if (div_remainder >= 48'(r_length)) begin
            div_quotient <= {div_quotient[46:0], 1'b1};
            if (div_count > 1) begin
                div_remainder <= {div_remainder_sub[46:0], div_dividend[div_count-2]};
            end
        end else begin
            div_quotient <= {div_quotient[46:0], 1'b0};
            if (div_count > 1) begin
                div_remainder <= {div_remainder[46:0], div_dividend[div_count-2]};
            end
        end
        div_count <= div_count - 1'b1;
    end
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        r_rms_val <= '0;
    end
    else if (state == S_P1_DIVIDE && div_count == 0) begin
        r_rms_val <= div_quotient[31:0]; // Latch E[x^2] = sum_sq / N
    end
  end

  // RSQRT LUT
  assign rsqrt_addr = r_rms_val[23:16]; // r_rms_val is Q24.8 so feed top 8 bits
  always_ff @(posedge clk) begin
    if (state == S_RSQRT_LATCH) begin
        r_inv_rms <= rsqrt_data; // Latch rsqrt data
    end
  end

  //SRAM read port
  always_comb begin
    sram0_rd_en = 0;
    sram0_rd_addr = 0;
    sram1_rd_en = 0;
    sram1_rd_addr = 0;

    case(state)
        S_P1_READ: begin
            sram0_rd_en = 1;
            sram0_rd_addr = r_src_base + r_idx;
        end
        S_P2_READ: begin
            sram0_rd_en = 1;
            sram0_rd_addr = r_src_base + r_idx;
            sram1_rd_en = 1;
            sram1_rd_addr = r_gamma_base + r_idx;
        end
        default: begin
            sram0_rd_en = 0;
            sram0_rd_addr = 0;
            sram1_rd_en = 0;
            sram1_rd_addr = 0;
        end
    endcase
  end
 
  // Latch input and gamma
  always_ff @(posedge clk) begin
    if (state == S_P2_CAPTURE) begin
        p_input <= signed'(sram0_rd_data);
        p_gamma <= signed'(sram1_rd_data);
    end
  end

  // Compute norm
  logic signed [15:0] sx; // input * gamma;
  logic signed [31:0] norm;
  logic signed [7:0] norm_trunc;
  always_comb begin
    // Multiply x * gamma first (int8 * int8 = int16, no shift)
    sx = 16'(signed'(p_input)) * 16'(signed'(p_gamma));
    // Then scale by inv_rms (Q0.16) and shift >> 16
    norm = (32'(sx) * 32'(signed'({1'b0, r_inv_rms}))) >>> 16;
    if (norm > 32'sd127) norm_trunc = 8'sd127;
    else if (norm < -32'sd128) norm_trunc = -8'sd128;
    else norm_trunc = norm[7:0];
  end

  // SRAM write port
  assign sram_wr_en = (state == S_P2_NORM);
  assign sram_wr_addr = r_dst_base + r_idx;
  assign sram_wr_data = norm_trunc;

  // Status
  assign busy = (state != S_IDLE);
  assign done = (state == S_DONE);
  assign cmd_ready = (state == S_IDLE);



endmodule