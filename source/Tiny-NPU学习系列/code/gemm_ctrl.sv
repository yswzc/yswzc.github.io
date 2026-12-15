module gemm_ctrl
    import npu_pkg::*;
    import isa_pkg::*;
    import fp16_utils_pkg::*;
#(
    parameter ARRAY_M = 16,
    parameter ARRAY_N = 16,
    parameter DATA_W  = 8,
    parameter ACC_W   = 32,
    parameter ADDR_W  = 16,
    parameter M_LOG2  = $clog2(ARRAY_M),
    parameter N_LOG2  = $clog2(ARRAY_N)
) (
    input logic clk,
    input logic rst_n,

    // Command interface
    input  logic              cmd_valid,
    output logic              cmd_ready,
    input  logic [ADDR_W-1:0] cmd_src0,
    input  logic [ADDR_W-1:0] cmd_src1,
    input  logic [ADDR_W-1:0] cmd_dst,
    input  logic [       7:0] cmd_flags,
    input  logic [      15:0] cmd_m,
    input  logic [      15:0] cmd_k,
    input  logic [      15:0] cmd_n,
    input  logic [      15:0] cmd_imm,
    input  logic              cmd_dtype,

    // Read SRAM interface 
    output logic              sram_rd_en,
    output logic [ADDR_W-1:0] sram_rd_addr,
    input  logic [DATA_W-1:0] sram_rd_data,

    // Write SRAM interface
    output logic              sram_wr_en,
    output logic [ADDR_W-1:0] sram_wr_addr,
    output logic [DATA_W-1:0] sram_wr_data,

    // ACC SRAM interface (intermediate register for k-tiles accumulation)
    output logic                     acc_rd_en,
    output logic        [ADDR_W-1:0] acc_rd_addr,
    input  logic signed [      31:0] acc_rd_data,
    output logic                     acc_wr_en,
    output logic        [ADDR_W-1:0] acc_wr_addr,
    output logic signed [      31:0] acc_wr_data,

    // Systolic array interface
    output logic                     sa_en,
    output logic                     sa_clear_acc,
    output logic                     sa_dtype,
    output logic signed [DATA_W-1:0] sa_a_col     [ARRAY_M],
    output logic signed [DATA_W-1:0] sa_b_row     [ARRAY_N],
    output logic signed [      15:0] sa_a_col_fp16[ARRAY_M],
    output logic signed [      15:0] sa_b_row_fp16[ARRAY_N],
    input  logic signed [ ACC_W-1:0] sa_acc_out   [ARRAY_M][ARRAY_N],

    // Status 
    output logic done,
    output logic busy
);

    // Command register
    logic [ADDR_W-1:0] r_src0, r_src1, r_dst;
    logic [15:0] r_m, r_k, r_n;
    logic r_transpose_b;
    logic r_requantize;
    logic r_dtype;
    logic [7:0] r_scale, r_shift;

    // State machine
    typedef enum logic [3:0] {
        S_IDLE,
        S_SETUP,
        S_TILE_SETUP,
        S_LOADA,
        S_LOADB,
        S_CLEAR,
        S_STREAM,
        S_STORE,
        S_TILE_NEXT,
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

    // Effective m, k, n for current tile
    logic [M_LOG2:0] m_eff;
    logic [N_LOG2:0] k_eff, n_eff;

    // Tiles number
    logic [3:0] m_tiles, k_tiles, n_tiles;  // Total number of tiles for M/K/N dimension
    logic [3:0] m_tile_cnt, k_tile_cnt, n_tile_cnt;  // Current tile cnt
    logic multi_k_tile;
    logic first_k_tile;
    logic last_k_tile;

    assign multi_k_tile = (k_tiles > 1);
    assign first_k_tile = (k_tile_cnt == 0);
    assign last_k_tile  = (k_tile_cnt == k_tiles - 1);


    // stream counter
    localparam LOG_MAX = (M_LOG2 > N_LOG2) ? M_LOG2 : N_LOG2;
    logic [LOG_MAX + 1:0] stream_all;  // Total number of streams for current tile
    logic [LOG_MAX + 1:0] stream_cnt;  // Current stream cnt

    // Tile base address
    logic [ADDR_W-1:0] a_tile_base, b_tile_base, c_tile_base;

    // Intermediate buffer
    logic signed [DATA_W-1:0] buff_a_col     [ARRAY_M][ARRAY_N];
    logic signed [DATA_W-1:0] buff_b_row     [ARRAY_N][ARRAY_N];
    logic signed [      15:0] buff_a_col_fp16[ARRAY_M][ARRAY_N];
    logic signed [      15:0] buff_b_row_fp16[ARRAY_N][ARRAY_N];

    // Load data cnt and phase;
    logic        [  M_LOG2:0] load_row;
    logic        [  N_LOG2:0] load_col;
    logic                     load_phase;
    //Stroe data cnt and phase;
    logic        [  M_LOG2:0] store_row;
    logic        [  N_LOG2:0] store_col;
    logic                     store_phase;
    // load high byte for fp16
    logic                     load_byte;
    // store high byte for fp16
    logic                     store_byte;
    // intermediate low byte for fp16
    logic        [DATA_W-1:0] low_byte;

    // FSM next state logic 
    always_comb begin
        state_next = state;
        case (state)
            S_IDLE: begin
                if (cmd_valid) state_next = S_SETUP;
            end
            S_SETUP: begin
                state_next = S_TILE_SETUP;
            end
            S_TILE_SETUP: begin
                state_next = S_LOADA;
            end
            S_LOADA: begin
                if (r_dtype) begin
                    if (load_phase && load_byte && (load_row == m_eff - 1) && (load_col == k_eff - 1)) begin
                        state_next = S_LOADB;
                    end
                end
                else begin
                    if (load_phase && (load_row == m_eff - 1) && (load_col == k_eff - 1)) begin
                        state_next = S_LOADB;
                    end
                end
            end
            S_LOADB: begin
                if (r_dtype) begin
                    if (load_phase && load_byte && (load_row == k_eff - 1) && (load_col == n_eff - 1)) begin
                        state_next = S_CLEAR;
                    end
                end
                else begin
                    if (load_phase && (load_row == k_eff - 1) && (load_col == n_eff - 1)) begin
                        state_next = S_CLEAR;
                    end
                end
            end
            S_CLEAR: begin
                state_next = S_STREAM;
            end
            S_STREAM: begin
                if (stream_cnt == stream_all - 1) state_next = S_STORE;
            end
            S_STORE: begin
                if (!multi_k_tile) begin  // single k tile write to dst sram directly by one cycle
                    if (r_dtype) begin
                        if (store_byte && (store_row == m_eff - 1) && (store_col == n_eff - 1)) begin
                            state_next = S_TILE_NEXT;
                        end
                    end
                    else begin
                        if ((store_row == m_eff - 1) && (store_col == n_eff - 1)) begin
                            state_next = S_TILE_NEXT;
                        end
                    end
                end
                else begin
                    if (first_k_tile) begin // if multi k tiles, the first only one cycle write to acc SRAM
                        if (store_row == m_eff - 1 && store_col == n_eff - 1) begin
                            state_next = S_TILE_NEXT;
                        end
                    end
                    else begin
                        // Middle and last tiles need two cycles to read firstly and write. Middle tiles write to acc sram and last tile write to dst sram
                        if (r_dtype) begin
                            if (last_k_tile) begin  // last k tile, need to write to dst sram, and fp16 need to write twice for low and high bytes
                                if (store_phase && store_byte && (store_row == m_eff - 1) && (store_col == n_eff - 1)) begin
                                    state_next = S_TILE_NEXT;
                                end
                            end
                            else begin  // middle k tile, just write to acc sram, don't need to split low/high byte
                                if (store_phase && (store_row == m_eff - 1) && (store_col == n_eff - 1)) begin
                                    state_next = S_TILE_NEXT;
                                end
                            end
                        end
                        else begin
                            if (store_phase && (store_row == m_eff - 1) && (store_col == n_eff -1)) begin
                                state_next = S_TILE_NEXT;
                            end
                        end
                    end
                end
            end
            S_TILE_NEXT: begin
                // loop: k -> n -> m
                if (k_tile_cnt < k_tiles - 1) begin
                    state_next = S_TILE_SETUP;
                end
                else if (n_tile_cnt < n_tiles - 1) begin
                    state_next = S_TILE_SETUP;
                end
                else if (m_tile_cnt < m_tiles - 1) begin
                    state_next = S_TILE_SETUP;
                end
                else begin
                    state_next = S_DONE;
                end
            end
            S_DONE: begin
                state_next = S_IDLE;
            end
            default: begin
                state_next = S_IDLE;
            end
        endcase
    end


    // Acc SRAM address for current element
    logic [ADDR_W-1:0] acc_element_addr;
    assign acc_element_addr = {{(16 - M_LOG2 - 1) {1'b0}}, store_row} * r_n + {{(16 - N_LOG2 - 1) {1'b0}}, store_col};
    // SRAM, ACC SRAM and systolic array interface control
    always_comb begin
        // SRAM and ACC interface initialize
        sram_rd_en   = '0;
        sram_rd_addr = '0;
        sram_wr_en   = '0;
        sram_wr_addr = '0;
        sram_wr_data = '0;
        acc_rd_en    = '0;
        acc_rd_addr  = '0;
        acc_wr_en    = '0;
        acc_wr_addr  = '0;
        acc_wr_data  = '0;
        sa_en        = '0;
        sa_clear_acc = '0;
        sa_dtype     = '0;
        for (integer i = 0; i < ARRAY_M; i++) begin
            sa_a_col[i]      = '0;
            sa_a_col_fp16[i] = '0;
        end
        for (integer i = 0; i < ARRAY_N; i++) begin
            sa_b_row[i]      = '0;
            sa_b_row_fp16[i] = '0;
        end
        busy      = (state != S_IDLE);
        done      = '0;
        cmd_ready = (state == S_IDLE);

        case (state)
            S_IDLE: begin
                busy      = 0;
                cmd_ready = 1;
            end
            S_LOADA: begin
                if (!load_phase) begin
                    sram_rd_en = 1;
                    if (r_dtype) begin
                        sram_rd_addr = a_tile_base + {{(16 - M_LOG2 - 1) {1'b0}}, load_row} * (r_k << 1) + ({{(16 - N_LOG2 - 1) {1'b0}}, load_col} << 1) + {15'b0, load_byte};
                    end
                    else begin
                        sram_rd_addr = a_tile_base + {{(16 - M_LOG2 - 1) {1'b0}}, load_row} * r_k + {{(16 - N_LOG2 - 1) {1'b0}}, load_col};
                    end
                end
            end
            S_LOADB: begin
                if (!load_phase) begin
                    sram_rd_en = 1;
                    if (r_dtype) begin
                        if (r_transpose_b) begin
                            sram_rd_addr = b_tile_base + {{(16 - N_LOG2 - 1) {1'b0}}, load_col} * (r_k << 1) + ({{(16 - N_LOG2 - 1) {1'b0}}, load_row} << 1) + {15'b0, load_byte};
                        end
                        else begin
                            sram_rd_addr = b_tile_base + {{(16 - N_LOG2 - 1) {1'b0}}, load_row} * (r_n << 1) + ({{(16 - N_LOG2 - 1) {1'b0}}, load_col} << 1) + {15'b0, load_byte};
                        end
                    end
                    else begin
                        if (r_transpose_b) begin
                            sram_rd_addr = b_tile_base + {{(16 - N_LOG2 - 1) {1'b0}}, load_col} * r_k + {{(16 - N_LOG2 - 1) {1'b0}}, load_row};
                        end
                        else begin
                            sram_rd_addr = b_tile_base + {{(16 - N_LOG2 - 1) {1'b0}}, load_row} * r_n + {{(16 - N_LOG2 - 1) {1'b0}}, load_col};
                        end
                    end
                end
            end
            S_CLEAR: begin
                sa_clear_acc = 1;
            end
            S_STREAM: begin
                sa_en    = 1;
                sa_dtype = r_dtype;
                // assign value to syslotic array input from buff (load data from SRAM)
                for (integer i = 0; i < ARRAY_M; i++) begin
                    automatic logic signed [LOG_MAX + 1:0] idxa = stream_cnt - 6'(i);
                    if (idxa >= 0 && idxa < (LOG_MAX + 2)'(k_eff) && i < m_eff) begin
                        sa_a_col[i]      = buff_a_col[i][idxa[N_LOG2-1:0]];
                        sa_a_col_fp16[i] = buff_a_col_fp16[i][idxa[N_LOG2-1:0]];
                    end
                    else begin
                        sa_a_col[i]      = '0;
                        sa_a_col_fp16[i] = '0;
                    end
                end
                for (integer i = 0; i < ARRAY_N; i++) begin
                    automatic logic signed [LOG_MAX + 1:0] idxb = stream_cnt - 6'(i);
                    if (idxb >= 0 && idxb < (LOG_MAX + 2)'(k_eff) && i < int'(n_eff)) begin
                        sa_b_row[i]      = buff_b_row[idxb[N_LOG2-1:0]][i];
                        sa_b_row_fp16[i] = buff_b_row_fp16[idxb[N_LOG2-1:0]][i];
                    end
                    else begin
                        sa_b_row[i]      = '0;
                        sa_b_row_fp16[i] = '0;
                    end
                end
            end
            S_STORE: begin
                sa_dtype = r_dtype;
                if (!multi_k_tile) begin
                    sram_wr_en = 1;
                    if (r_dtype) begin
                        automatic
                        logic [15:0]
                        final_store_fp16 = fp32_to_fp16(
                            sa_acc_out[store_row[M_LOG2-1:0]][store_col[N_LOG2-1:0]]
                        );
                        sram_wr_addr = c_tile_base + {{(16 - M_LOG2 - 1) {1'b0}}, store_row} * (r_n << 1) + ({{(16 - N_LOG2 - 1) {1'b0}}, store_col} << 1) + {15'b0, store_byte};
                        sram_wr_data = store_byte ? final_store_fp16[15:8] : final_store_fp16[7:0];
                    end
                    else begin
                        sram_wr_addr = c_tile_base + {{(16 - M_LOG2 - 1) {1'b0}}, store_row} * r_n + {{(16 - N_LOG2 - 1) {1'b0}}, store_col};
                        if (r_requantize)
                            sram_wr_data = requantize(
                                sa_acc_out[store_row[M_LOG2-1:0]][store_col[N_LOG2-1:0]],
                                r_scale,
                                r_shift
                            );
                        else
                            sram_wr_data = saturate_i8(
                                sa_acc_out[store_row[M_LOG2-1:0]][store_col[N_LOG2-1:0]]
                            );
                    end
                end
                else begin
                    if (first_k_tile) begin // first k tile, write to acc sram directly. one cycle for write, not to read
                        acc_wr_en   = 1;
                        acc_wr_addr = acc_element_addr;
                        acc_wr_data = sa_acc_out[store_row[M_LOG2-1:0]][store_col[N_LOG2-1:0]];
                    end
                    else begin
                        if (last_k_tile) begin
                            if (store_phase) begin
                                sram_wr_en = 1;
                                if (r_dtype) begin
                                    automatic
                                    logic [15:0]
                                    final_store_fp16 = fp32_to_fp16(
                                        fp32_add(
                                            sa_acc_out[store_row[M_LOG2-1:0]][store_col[N_LOG2-1:0]],
                                            acc_rd_data)
                                    );
                                    sram_wr_addr = c_tile_base + {{(16 - M_LOG2 - 1) {1'b0}}, store_row} * (r_n << 1) + ({{(16 - N_LOG2 - 1) {1'b0}}, store_col} << 1) + {15'b0, store_byte};
                                    sram_wr_data = store_byte ? final_store_fp16[15:8] : final_store_fp16[7:0];
                                end
                                else begin
                                    sram_wr_addr = c_tile_base + {{(16 - M_LOG2 - 1) {1'b0}}, store_row} * r_n + {{(16 - N_LOG2 - 1) {1'b0}}, store_col};
                                    if (r_requantize)
                                        sram_wr_data = requantize(
                                            sa_acc_out[store_row[M_LOG2-1:0]][store_col[N_LOG2-1:0]] + acc_rd_data,
                                            r_scale,
                                            r_shift
                                        );
                                    else
                                        sram_wr_data = saturate_i8(
                                            sa_acc_out[store_row[M_LOG2-1:0]][store_col[N_LOG2-1:0]] + acc_rd_data
                                        );
                                end
                            end
                            else begin
                                acc_rd_en   = 1;
                                acc_rd_addr = acc_element_addr;
                            end
                        end
                        else begin  // if middle k tile , need two cycles for read and write
                            if (!store_phase) begin
                                acc_rd_en   = 1;
                                acc_rd_addr = acc_element_addr;
                            end
                            else begin
                                acc_wr_en = 1;
                                acc_wr_addr = acc_element_addr;
                                acc_wr_data = r_dtype ? fp32_add(
                                    sa_acc_out[store_row[M_LOG2-1:0]][store_col[N_LOG2-1:0]],
                                    acc_rd_data
                                ) : sa_acc_out[store_row[M_LOG2-1:0]][store_col[N_LOG2-1:0]] +
                                    acc_rd_data;
                            end
                        end
                    end
                end
            end
            S_DONE: begin
                done = 1;
            end
            default: ;
        endcase

    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            // command interface
            r_src0        <= '0;
            r_src1        <= '0;
            r_dst         <= '0;
            r_m           <= '0;
            r_k           <= '0;
            r_n           <= '0;
            r_transpose_b <= '0;
            r_requantize  <= '0;
            r_dtype       <= '0;
            r_scale       <= '0;
            r_shift       <= '0;
            // buffer initialize
            for (integer i = 0; i < ARRAY_M; i++) begin
                for (integer j = 0; j < ARRAY_N; j++) begin
                    buff_a_col[i][j]      <= '0;
                    buff_a_col_fp16[i][j] <= '0;
                end
            end
            for (integer i = 0; i < ARRAY_N; i++) begin
                for (integer j = 0; j < ARRAY_N; j++) begin
                    buff_b_row[i][j]      <= '0;
                    buff_b_row_fp16[i][j] <= '0;
                end
            end
            //
            load_phase  <= '0;
            load_byte   <= '0;
            store_phase <= '0;
            store_byte  <= '0;
            load_row    <= '0;
            load_col    <= '0;
            store_row   <= '0;
            store_col   <= '0;
            stream_all  <= '0;
            stream_cnt  <= '0;
            m_tiles     <= '0;
            n_tiles     <= '0;
            k_tiles     <= '0;
            m_tile_cnt  <= '0;
            n_tile_cnt  <= '0;
            k_tile_cnt  <= '0;
            m_eff       <= '0;
            n_eff       <= '0;
            k_eff       <= '0;
            a_tile_base <= '0;
            b_tile_base <= '0;
            c_tile_base <= '0;
        end
        else begin
            case (state)
                S_IDLE: begin
                    if (cmd_valid) begin
                        r_src0        <= cmd_src0;
                        r_src1        <= cmd_src1;
                        r_dst         <= cmd_dst;
                        r_m           <= cmd_m;
                        r_k           <= cmd_k;
                        r_n           <= cmd_n;
                        r_transpose_b <= cmd_flags[FLAG_TRANSPOSE_B];
                        r_requantize  <= cmd_flags[FLAG_REQUANT];
                        r_scale       <= cmd_imm[7:0];
                        r_shift       <= cmd_imm[15:8];
                        r_dtype       <= cmd_dtype;
                    end
                end

                S_SETUP: begin
                    m_tiles    <= 4'((int'(r_m) + ARRAY_M - 1) >> M_LOG2);
                    k_tiles    <= 4'((int'(r_k) + ARRAY_N - 1) >> N_LOG2);
                    n_tiles    <= 4'((int'(r_n) + ARRAY_N - 1) >> N_LOG2);
                    m_tile_cnt <= '0;
                    k_tile_cnt <= '0;
                    n_tile_cnt <= '0;
                end

                S_TILE_SETUP: begin
                    automatic logic [15:0] m_remain = r_m - m_tile_cnt * ARRAY_M;
                    automatic logic [15:0] n_remain = r_n - n_tile_cnt * ARRAY_N;
                    automatic logic [15:0] k_remain = r_k - k_tile_cnt * ARRAY_N;

                    m_eff <= (m_remain > ARRAY_M) ? ARRAY_M : m_remain[M_LOG2:0];
                    n_eff <= (n_remain > ARRAY_N) ? ARRAY_N : n_remain[N_LOG2:0];
                    k_eff <= (k_remain > ARRAY_N) ? ARRAY_N : k_remain[N_LOG2:0];
                    if (r_dtype) begin
                        a_tile_base <= r_src0 + ({{(16 - M_LOG2 - 4){1'b0}}, m_tile_cnt, {M_LOG2{1'b0}}} * (r_k << 1)) + ({{(16 - N_LOG2 - 4){1'b0}}, k_tile_cnt, {(N_LOG2){1'b0}}} << 1);
                        if (r_transpose_b) begin
                            b_tile_base <= r_src1 + ({{(16 - N_LOG2 - 4){1'b0}}, n_tile_cnt, {(N_LOG2){1'b0}}} * (r_k << 1)) + ({{(16 - N_LOG2 - 4){1'b0}}, k_tile_cnt, {(N_LOG2){1'b0}}} << 1);
                        end
                        else begin
                            b_tile_base <= r_src1 + ({{(16 - N_LOG2 - 4){1'b0}}, k_tile_cnt, {(N_LOG2){1'b0}}} * (r_n << 1)) + ({{(16 - N_LOG2 - 4){1'b0}}, n_tile_cnt, {(N_LOG2){1'b0}}} << 1);
                        end
                        c_tile_base <= r_dst + ({{(16 - M_LOG2 - 4){1'b0}}, m_tile_cnt, {(M_LOG2){1'b0}}} * (r_n << 1)) + ({{(16 - N_LOG2 - 4){1'b0}}, n_tile_cnt, {(N_LOG2){1'b0}}} << 1);
                    end
                    else begin
                        a_tile_base <= r_src0 + ({{(16 - M_LOG2 - 4){1'b0}}, m_tile_cnt, {(M_LOG2){1'b0}}} * (r_k)) + ({{(16 - N_LOG2 - 4){1'b0}}, k_tile_cnt, {(N_LOG2){1'b0}}});
                        if (r_transpose_b) begin
                            b_tile_base <= r_src1 + ({{(16 - N_LOG2 - 4){1'b0}}, n_tile_cnt, {(N_LOG2){1'b0}}} * (r_k)) + ({{(16 - N_LOG2 - 4){1'b0}}, k_tile_cnt, {(N_LOG2){1'b0}}});
                        end
                        else begin
                            b_tile_base <= r_src1 + ({{(16 - N_LOG2 - 4){1'b0}}, k_tile_cnt, {(N_LOG2){1'b0}}} * (r_n)) + ({{(16 - N_LOG2 - 4){1'b0}}, n_tile_cnt, {(N_LOG2){1'b0}}});
                        end
                        c_tile_base <= r_dst + ({{(16 - M_LOG2 - 4){1'b0}}, m_tile_cnt, {(M_LOG2){1'b0}}} * (r_n)) + ({{(16 - N_LOG2 - 4){1'b0}}, n_tile_cnt, {(N_LOG2){1'b0}}});
                    end
                    load_phase  <= '0;
                    load_byte   <= '0;
                    store_phase <= '0;
                    store_byte  <= '0;
                    load_row    <= '0;
                    load_col    <= '0;
                    store_row   <= '0;
                    store_col   <= '0;
                    stream_all  <= '0;
                    stream_cnt  <= '0;
                end

                S_LOADA: begin
                    if (!load_phase) begin
                        load_phase <= 1;
                    end
                    else begin
                        load_phase <= 0;
                        if (r_dtype) begin
                            if (!load_byte) begin
                                low_byte = sram_rd_data;
                                load_byte <= 1;
                            end
                            else begin
                                load_byte <= 0;
                                buff_a_col_fp16[load_row[M_LOG2-1:0]][load_col[N_LOG2-1:0]] <= signed'({
                                    sram_rd_data, low_byte
                                });
                                if (load_col == k_eff - 1) begin
                                    load_col <= '0;
                                    if (load_row == m_eff - 1) begin
                                        load_row <= '0;
                                    end
                                    else begin
                                        load_row <= load_row + 1'b1;
                                    end
                                end
                                else begin
                                    load_col <= load_col + 1'b1;
                                end
                            end
                        end
                        else begin
                            buff_a_col[load_row[M_LOG2-1:0]][load_col[N_LOG2-1:0]] <= signed'(sram_rd_data);
                            if (load_col == k_eff - 1) begin
                                load_col <= '0;
                                if (load_row == m_eff - 1) begin
                                    load_row <= '0;
                                end
                                else begin
                                    load_row <= load_row + 1'b1;
                                end
                            end
                            else begin
                                load_col <= load_col + 1'b1;
                            end
                        end
                    end
                end

                S_LOADB: begin
                    if (!load_phase) begin
                        load_phase <= 1;
                    end
                    else begin
                        load_phase <= 0;
                        if (r_dtype) begin
                            if (!load_byte) begin
                                low_byte = sram_rd_data;
                                load_byte <= 1;
                            end
                            else begin
                                load_byte <= 0;
                                buff_b_row_fp16[load_row[N_LOG2-1:0]][load_col[N_LOG2-1:0]] <= signed'({
                                    sram_rd_data, low_byte
                                });
                                if (load_col == n_eff - 1) begin
                                    load_col <= '0;
                                    if (load_row == k_eff - 1) begin
                                        load_row <= '0;
                                    end
                                    else begin
                                        load_row <= load_row + 1'b1;
                                    end
                                end
                                else begin
                                    load_col <= load_col + 1'b1;
                                end
                            end
                        end
                        else begin
                            buff_b_row[load_row[N_LOG2-1:0]][load_col[N_LOG2-1:0]] <= signed'(sram_rd_data);
                            if (load_col == n_eff - 1) begin
                                load_col <= '0;
                                if (load_row == k_eff - 1) begin
                                    load_col <= '0;
                                    load_row <= '0;
                                end
                                else begin
                                    load_row <= load_row + 1'b1;
                                end
                            end
                            else begin
                                load_col <= load_col + 1'b1;
                            end
                        end
                    end
                end

                S_CLEAR: begin
                    stream_all <= m_eff + n_eff + k_eff - 1;
                    stream_cnt <= '0;
                end

                S_STREAM: begin
                    stream_cnt <= stream_cnt + 1'b1;
                end

                S_STORE: begin
                    if (!multi_k_tile) begin
                        if (r_dtype) begin
                            if (!store_byte) begin
                                store_byte <= 1'b1;
                            end
                            else begin
                                store_byte <= 1'b0;
                                if (store_col == n_eff - 1) begin
                                    if (store_row == m_eff - 1) begin
                                        store_col <= 0;
                                        store_row <= 0;
                                    end
                                    else begin
                                        store_row <= store_row + 1'b1;
                                    end
                                    store_col <= '0;
                                end
                                else begin
                                    store_col <= store_col + 1'b1;
                                end
                            end
                        end
                        else begin
                            if (store_col == n_eff - 1) begin
                                if (store_row == m_eff - 1) begin
                                    store_col <= 0;
                                    store_row <= 0;
                                end
                                else begin
                                    store_row <= store_row + 1'b1;
                                end
                                store_col <= '0;
                            end
                            else begin
                                store_col <= store_col + 1'b1;
                            end
                        end
                    end
                    else begin
                        if (first_k_tile) begin
                            if (store_col == n_eff - 1) begin
                                if (store_row == m_eff - 1) begin
                                    store_col <= 0;
                                    store_row <= 0;
                                end
                                else begin
                                    store_row <= store_row + 1'b1;
                                end
                                store_col <= '0;
                            end
                            else begin
                                store_col <= store_col + 1'b1;
                            end
                        end
                        else begin
                            if (!store_phase) begin
                                store_phase <= 1'b1;
                            end
                            else begin
                                if (last_k_tile) begin
                                    if (r_dtype) begin
                                        if (!store_byte) begin
                                            store_byte <= 1'b1;
                                        end
                                        else begin
                                            store_byte  <= 1'b0;
                                            store_phase <= 1'b0;
                                            if (store_col == n_eff - 1) begin
                                                if (store_row == m_eff - 1) begin
                                                    store_col <= 0;
                                                    store_row <= 0;
                                                end
                                                else begin
                                                    store_row <= store_row + 1'b1;
                                                end
                                                store_col <= '0;
                                            end
                                            else begin
                                                store_col <= store_col + 1'b1;
                                            end
                                        end
                                    end
                                    else begin
                                        store_phase <= 1'b0;
                                        if (store_col == n_eff - 1) begin
                                            if (store_row == m_eff - 1) begin
                                                store_col <= 0;
                                                store_row <= 0;
                                            end
                                            else begin
                                                store_row <= store_row + 1'b1;
                                            end
                                            store_col <= '0;
                                        end
                                        else begin
                                            store_col <= store_col + 1'b1;
                                        end
                                    end
                                end
                                else begin
                                    store_phase <= 1'b0;
                                    if (store_col == n_eff - 1) begin
                                        if (store_row == m_eff - 1) begin
                                            store_col <= 0;
                                            store_row <= 0;
                                        end
                                        else begin
                                            store_row <= store_row + 1'b1;
                                        end
                                        store_col <= '0;
                                    end
                                    else begin
                                        store_col <= store_col + 1'b1;
                                    end
                                end
                            end
                        end
                    end
                end

                S_TILE_NEXT: begin
                    if (k_tile_cnt == k_tiles - 1) begin
                        k_tile_cnt <= '0;
                        if (m_tile_cnt == m_tiles - 1) begin
                            m_tile_cnt <= '0;
                            if (n_tile_cnt == n_tiles - 1) begin
                                n_tile_cnt <= '0;
                            end
                            else begin
                                n_tile_cnt <= n_tile_cnt + 1'b1;
                            end
                        end
                        else begin
                            m_tile_cnt <= m_tile_cnt + 1'b1;
                        end
                    end
                    else begin
                        k_tile_cnt <= k_tile_cnt + 1'b1;
                    end
                end
                default: ;
            endcase
        end
    end

    function automatic [ACC_W-1:0] fp32_add(input logic signed [ACC_W-1:0] ina,
                                            input logic signed [ACC_W-1:0] inb);

        logic sx, sy, sr;
        logic [7:0] ex, ey, er;
        logic [22:0] mx, my, mr;
        logic [26:0] wx, wy;
        logic [26:0] wl, ws, wr;
        logic [27:0] wsum;
        logic sl, ss;
        logic [7:0] el, es;
        logic [4:0] lzc;
        logic [7:0] exp_diff;
        logic       sticky;
        logic sticky_bit, g_bit, r_bit;
        integer i;
        logic is_a_inf, is_b_inf;
        logic is_a_nan, is_b_nan;
        logic is_a_zero, is_b_zero;
        logic signed [ACC_W-1:0] fp16_add_result;

        sx        = ina[31];
        sy        = inb[31];
        ex        = ina[30:23];
        ey        = inb[30:23];
        mx        = ina[22:0];
        my        = inb[22:0];

        is_a_inf  = ((ex == 8'hFF) && (mx == 23'h00_0000));
        is_b_inf  = ((ey == 8'hFF) && (my == 23'h00_0000));
        is_a_nan  = ((ex == 8'hFF) && (mx != 23'h00_0000));
        is_b_nan  = ((ey == 8'hFF) && (my != 23'h00_0000));
        is_a_zero = ((ex == 8'h00) && (mx == 23'h00_0000));
        is_b_zero = ((ey == 8'h00) && (my == 23'h00_0000));

        // 特殊情况判断
        if (is_a_nan || is_b_nan) begin
            fp16_add_result = {1'b0, 8'hFF, 23'h40_0000};
            return fp16_add_result;
        end
        if (is_a_inf && is_b_inf) begin
            if (sx != sy) begin
                fp16_add_result = {1'b0, 8'hFF, 23'h40_0000};
                return fp16_add_result;
            end
            fp16_add_result = ina;
            return fp16_add_result;
        end
        if (is_a_inf) begin
            fp16_add_result = ina;
            return fp16_add_result;
        end
        if (is_b_inf) begin
            fp16_add_result = inb;
            return fp16_add_result;
        end
        if (is_a_zero && is_b_zero) begin
            fp16_add_result = {sx & sy, 31'h0000_0000};
            return fp16_add_result;
        end
        if (is_a_zero) begin
            fp16_add_result = inb;
            return fp16_add_result;
        end
        if (is_b_zero) begin
            fp16_add_result = ina;
            return fp16_add_result;
        end

        // 1.massant + 3b'GRS
        wx = {1'b1, mx, 3'b000};
        wy = {1'b1, my, 3'b000};

        // 找到最大的指数，进行指数预对齐
        if ((ey > ex) || ((ey == ex) && (my > mx))) begin
            sl = sy;
            el = ey;
            wl = wy;
            ss = sx;
            es = ex;
            ws = wx;
        end
        else begin
            sl = sx;
            el = ex;
            wl = wx;
            ss = sy;
            es = ey;
            ws = wy;
        end

        // 根据指数进行尾数对齐
        exp_diff = el - es;
        er       = el;

        // sticky 更新与尾数对齐
        sticky   = 0;
        if (exp_diff > 8'sd27) begin
            sticky = |ws;
            ws     = '0;
        end
        else begin
            for (i = 0; i < 26; i++) begin
                if (i[7:0] < exp_diff) sticky = sticky | ws[i];
            end
            ws = ws >> exp_diff;
        end
        ws[0] = ws[0] | sticky;

        // 进行尾数加法
        if (sl == ss) begin
            wsum = {1'b0, wl} + {1'b0, ws};
            sr   = sl;
        end
        if (sl != ss) begin
            wsum = {1'b0, wl} - {1'b0, ws};
            sr   = sl;
            if (wsum == 28'b000_0000) begin
                fp16_add_result = 32'h0000_0000;
                return fp16_add_result;
            end
        end

        // 判断尾数加法后是否溢出
        er = el;
        if (wsum[27]) begin
            sticky  = wsum[0];
            wsum    = wsum >> 1;
            wsum[0] = wsum[0] | sticky;
            er      = er + 1'b1;
            if (er == 8'hFF) begin
                fp16_add_result = {sr, 8'hFF, 23'h00_0000};
                return fp16_add_result;
            end
        end

        // 如果没有溢出的话，就开始寻找隐藏位，来更新指数
        lzc = 0;
        while (!wsum[26]) begin
            if (er <= 1) begin
                fp16_add_result = {sr, 31'h0000_0000};
                return fp16_add_result;
            end
            lzc  = lzc + 1'b1;
            wsum = wsum << 1;
            er   = er - 1'b1;
        end

        // Round 进行取舍
        begin
            logic guard, round_bit, sticky_bit;
            logic round_up;
            guard      = wsum[2];
            round_bit  = wsum[1];
            sticky_bit = wsum[0];
            if (guard & (round_bit | sticky_bit | wsum[3])) begin
                wsum[27:3] = wsum[27:3] + 1'b1;
                if (wsum[27]) begin
                    wsum = wsum >> 1;
                    er   = er + 1'b1;
                    if (er == 8'hFF) begin
                        fp16_add_result = {sr, 8'hFF, 23'h00_0000};
                        return fp16_add_result;
                    end
                end
            end
        end

        fp16_add_result = {sr, er, wsum[25:3]};

        return fp16_add_result;
    endfunction


endmodule
