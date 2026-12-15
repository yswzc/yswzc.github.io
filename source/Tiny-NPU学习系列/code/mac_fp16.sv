module mac_fp16 #(
    parameter DATA_W = 16,
    parameter ACC_W  = 32
) (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              en,
    input  logic              clear,
    input  logic [DATA_W-1:0] a_in,
    input  logic [DATA_W-1:0] b_in,
    output logic [ ACC_W-1:0] acc_out
);

    logic a_sign, b_sign;
    logic [4:0] a_exp, b_exp;
    logic [9:0] a_mant, b_mant;

    logic is_a_zero, is_b_zero;
    logic is_a_inf, is_b_inf;
    logic is_a_nan, is_b_nan;

    always_comb begin
        a_sign    = a_in[15];
        b_sign    = b_in[15];
        a_exp     = a_in[14:10];
        b_exp     = b_in[14:10];
        a_mant    = a_in[9:0];
        b_mant    = b_in[9:0];

        is_a_zero = (a_exp == '0) && (a_mant == '0);
        is_b_zero = (b_exp == '0) && (b_mant == '0);
        is_a_inf  = (a_exp == 5'h1F) && (a_mant == '0);
        is_b_inf  = (b_exp == 5'h1F) && (b_mant == '0);
        is_a_nan  = (a_exp == 5'h1F) && (a_mant != '0);
        is_b_nan  = (b_exp == 5'h1F) && (b_mant != '0);
    end

    logic signed [ACC_W-1:0] product;
    logic en_d, clear_d;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            product <= '0;
            en_d    <= 0;
            clear_d <= 0;
        end
        else begin
            en_d    <= en;
            clear_d <= clear;
            if (en) begin
                product <= fp16_mul(
                    a_sign,
                    a_exp,
                    a_mant,
                    b_sign,
                    b_exp,
                    b_mant,
                    is_a_zero,
                    is_a_inf,
                    is_a_nan,
                    is_b_zero,
                    is_b_inf,
                    is_b_nan
                );
            end
            else begin
                product <= '0;
            end
        end
    end

    logic signed [ACC_W-1:0] acc_reg;
    logic signed [  ACC_W:0] acc_ext;

    assign acc_ext = {acc_reg[ACC_W-1], acc_reg} + {product[ACC_W-1], product};

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_reg <= '0;
        end
        else if (clear_d) begin
            acc_reg <= '0;
        end
        else if (en_d) begin
            acc_reg <= fp32_add(acc_reg, product);
        end
    end

    assign acc_out = acc_reg;

    // 检测尾数中第一个1的位置
    function automatic logic [3:0] lzc10(input logic [9:0] value);
        integer i;
        logic   found;

        begin
            lzc10 = 4'd10;
            found = 1'b0;

            for (i = 9; i >= 0; i = i - 1) begin
                if (!found && value[i]) begin
                    lzc10 = 4'(9 - i);
                    found = 1'b1;
                end
            end
        end
    endfunction


    function automatic [ACC_W-1:0] fp16_mul(
        input logic a_sign, input logic [4:0] a_exp, input logic [9:0] a_mant, input logic b_sign,
        input logic [4:0] b_exp, input logic [9:0] b_mant, input logic is_a_zero, is_a_inf,
        is_a_nan, input logic is_b_zero, is_b_inf, is_b_nan);

        logic signed [ACC_W-1:0] fp16_mul_result;
        logic [10:0] full_mant_a, full_mant_b;
        logic signed [ 7:0] exp_raw;
        logic               full_flag;
        logic               sign_result;
        logic        [21:0] mant_product;
        logic        [22:0] mant_result;
        logic        [ 7:0] exp_result;
        logic [3:0] lz_a, lz_b;
        logic signed [7:0] exp_a, exp_b;

        lz_a        = lzc10(a_mant);
        lz_b        = lzc10(b_mant);

        // 计算符号位的结果
        sign_result = a_sign ^ b_sign;

        // nan * any = nan
        if (is_a_nan || is_b_nan) begin
            fp16_mul_result = {1'b0, 8'hFF, 23'h40_0000};
            return fp16_mul_result;
        end
        // inf * zero = nan
        else if ((is_a_inf && is_b_zero) || (is_b_inf && is_a_zero)) begin
            fp16_mul_result = {1'b0, 8'hFF, 23'h40_0000};
            return fp16_mul_result;
        end
        // inf * finite = inf
        else if (is_a_inf || is_b_inf) begin
            fp16_mul_result = {sign_result, 8'hFF, 23'h00_0000};
            return fp16_mul_result;
        end
        // zero
        else if (is_a_zero || is_b_zero) begin
            fp16_mul_result = {sign_result, 31'h0000_0000};
            return fp16_mul_result;
        end

        // 计算尾数全值以及原始的指数结果
        if (a_exp != 0) begin
            full_mant_a = {1'b1, a_mant};
            exp_a       = $signed({3'b000, a_exp}) - 8'sd15;
        end
        else begin
            full_mant_a = {1'b0, a_mant} << (lz_a + 1);
            exp_a       = -8'sd15 - $signed({4'b0000, lz_a});
        end

        if (b_exp != 0) begin
            full_mant_b = {1'b1, b_mant};
            exp_b       = $signed({3'b000, b_exp}) - 8'sd15;
        end
        else begin
            full_mant_b = {1'b0, b_mant} << (lz_b + 1);
            exp_b       = -8'sd15 - $signed({4'b0000, lz_b});
        end

        // 指数相加 尾数相乘
        mant_product = full_mant_a * full_mant_b;
        exp_raw      = exp_a + exp_b;

        // 判断尾数是否溢出，如果尾数最高位是1，则尾数溢出，需要将指数位加1
        if (mant_product[21]) begin
            full_flag = 1'b1;
            exp_raw   = exp_raw + 1'b1;
        end
        else begin
            full_flag = 1'b0;
        end

        // 得到指数结果=原始指数值+偏移量127
        exp_result = $unsigned(exp_raw + signed'(8'd127));

        // 特殊结果判断
        if (exp_result >= 8'hFF) begin
            fp16_mul_result = {sign_result, 8'hFF, 23'h00_0000};
            return fp16_mul_result;
        end
        else if (exp_result <= 8'h00) begin
            fp16_mul_result = {sign_result, 31'h0000_0000};
            return fp16_mul_result;
        end

        // 最终尾数部分的结果，如果溢出了，就将第22位作为隐藏位，尾数部分取【20:0】，再补上00凑齐尾数；
        // 如果没有溢出，就将第22位做为隐藏位，尾数部分取【19:0】，再补上000凑齐尾数；
        if (full_flag) begin
            mant_result = {mant_product[20:0], 2'b00};
        end
        else begin
            mant_result = {mant_product[19:0], 3'b000};
        end

        // 将最终的符合结果，指数结果与尾数结果进行拼接，得到最后的乘法结果
        fp16_mul_result = {sign_result, exp_result, mant_result};

        return fp16_mul_result;
    endfunction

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
