`timescale 1ns/1ps

// F(2x2,3x3) with one feature read per cycle and LANES consecutive U
// coefficients per weight read. External read data is combinational.
// LANES = 1, 2 or 4. HEIGHT and WIDTH must be positive and even.
module YOLO_WINOGRAD_FINAL #(
    parameter integer IN_CHANNELS = 64,
    parameter integer OUT_CHANNELS = 64,
    parameter integer HEIGHT = 40,
    parameter integer WIDTH = 40,
    parameter integer LANES = 4,
    parameter integer PIPELINED = 1,
    parameter integer IC_BITS = IN_CHANNELS > 1 ? $clog2(IN_CHANNELS) : 1,
    parameter integer OC_BITS = OUT_CHANNELS > 1 ? $clog2(OUT_CHANNELS) : 1,
    parameter integer PIXEL_BITS = $clog2(HEIGHT * WIDTH),
    parameter integer WEIGHT_BITS = $clog2(OUT_CHANNELS * IN_CHANNELS * 16 / LANES)
) (
    input wire clk, reset, start,
    output reg busy, done, output_valid,
    output reg [OC_BITS-1:0] output_channel,
    output reg [PIXEL_BITS-1:0] output_address,
    output reg signed [19:0] output_data,
    output wire [$clog2(IN_CHANNELS * HEIGHT * WIDTH)-1:0] feature_address,
    input wire signed [19:0] feature_read,
    output wire [WEIGHT_BITS-1:0] weight_address,
    input wire [20*LANES-1:0] weight_read,
    output wire [OC_BITS-1:0] bias_address,
    input wire signed [31:0] bias_read
);
    localparam integer GROUPS = 16 / LANES;
    localparam integer GROUP_BITS = $clog2(GROUPS);
    localparam integer V_BITS = 22; // At most four signed 20-bit inputs.
    localparam integer PROD_BITS = V_BITS + 20;
    localparam [3:0] IDLE = 0, LOAD = 1, BT = 2, B = 3, ISSUE = 4,
                     DRAIN = 5, AT = 6, A = 7, EMIT = 8;

    reg [3:0] state;
    reg [IC_BITS-1:0] input_channel;
    reg [OC_BITS-1:0] kernel_channel;
    reg [$clog2(WIDTH)-1:0] tile_x;
    reg [$clog2(HEIGHT)-1:0] tile_y;
    reg [3:0] pixel;
    reg [GROUP_BITS-1:0] group_index;
    reg signed [19:0] d [0:15];
    reg signed [20:0] bt [0:15];
    wire [16*V_BITS-1:0] transformed;
    reg [16*V_BITS-1:0] v_cache [0:IN_CHANNELS-1];
    reg [16*V_BITS-1:0] v_row;
    reg [20*LANES-1:0] weights_q;
    reg [GROUP_BITS-1:0] group_q;
    reg valid_q, last_q;
    wire [GROUP_BITS-1:0] retire_group;
    wire retire_valid, retire_last;
    wire signed [47:0] m [0:15];
    reg signed [47:0] at_tile [0:7];
    reg signed [47:0] result [0:3];
    integer i;

    wire signed [$clog2(HEIGHT+2):0] source_y =
        $signed({1'b0, tile_y}) + $signed({1'b0, pixel[3:2]}) - 1;
    wire signed [$clog2(WIDTH+2):0] source_x =
        $signed({1'b0, tile_x}) + $signed({1'b0, pixel[1:0]}) - 1;
    wire padded = source_y < 0 || source_y >= HEIGHT || source_x < 0 || source_x >= WIDTH;
    assign feature_address = padded ? 0 :
        input_channel * HEIGHT * WIDTH + source_y * WIDTH + source_x;
    assign weight_address = (kernel_channel * IN_CHANNELS + input_channel) * GROUPS + group_index;
    assign bias_address = kernel_channel;
    wire last_issue = input_channel == IN_CHANNELS-1 && group_index == GROUPS-1;

    genvar row, lane, group;
    generate
        for (row = 0; row < 16; row = row + 4) begin : input_transform
            assign transformed[(row+0)*V_BITS +: V_BITS] = bt[row] - bt[row+2];
            assign transformed[(row+1)*V_BITS +: V_BITS] = bt[row+1] + bt[row+2];
            assign transformed[(row+2)*V_BITS +: V_BITS] = bt[row+2] - bt[row+1];
            assign transformed[(row+3)*V_BITS +: V_BITS] = bt[row+1] - bt[row+3];
        end
        if (PIPELINED) begin : product_tags
            reg [GROUP_BITS-1:0] group_p;
            reg valid_p, last_p;
            always @(posedge clk or posedge reset) begin
                if (reset) begin
                    valid_p <= 0;
                    last_p <= 0;
                    group_p <= 0;
                end else begin
                    valid_p <= valid_q;
                    last_p <= last_q;
                    group_p <= group_q;
                end
            end
            assign retire_valid = valid_p;
            assign retire_last = last_p;
            assign retire_group = group_p;
        end else begin : operand_tags
            assign retire_valid = valid_q;
            assign retire_last = last_q;
            assign retire_group = group_q;
        end
        for (lane = 0; lane < LANES; lane = lane + 1) begin : mac
            wire signed [V_BITS-1:0] v = v_row[(group_q*LANES+lane)*V_BITS +: V_BITS];
            wire signed [19:0] u = weights_q[lane*20 +: 20];
            wire signed [PROD_BITS-1:0] product = v * u;
            wire signed [PROD_BITS-1:0] product_for_rounding;
            if (PIPELINED) begin : register_product
                reg signed [PROD_BITS-1:0] product_q;
                always @(posedge clk) if (valid_q) product_q <= product;
                assign product_for_rounding = product_q;
            end else begin : fused_product
                assign product_for_rounding = product;
            end
            wire signed [47:0] rounded = (product_for_rounding >>> 16) +
                (product_for_rounding[15] ? 48'sd1 : 48'sd0);
            // Reuse one adder for all groups served by this lane.
            reg signed [47:0] acc [0:GROUPS-1];
            wire signed [47:0] next_acc = acc[retire_group] + rounded;
            integer g;
            always @(posedge clk or posedge reset) begin
                if (reset) begin
                    for (g = 0; g < GROUPS; g = g + 1) acc[g] <= 0;
                end else if (state == A) begin
                    for (g = 0; g < GROUPS; g = g + 1) acc[g] <= 0;
                end else if (retire_valid) acc[retire_group] <= next_acc;
            end
            for (group = 0; group < GROUPS; group = group + 1) begin : acc_output
                assign m[group*LANES+lane] = acc[group];
            end
        end
    endgenerate

    // One cache write per transformed input channel. Register the read so
    // Quartus can map it to block RAM. Tags move alongside the data.
    always @(posedge clk) begin
        if (state == B) v_cache[input_channel] <= transformed;
        if (state == ISSUE) v_row <= v_cache[input_channel];
        if (state == ISSUE) weights_q <= weight_read;
        if (state == LOAD) d[pixel] <= padded ? 20'sd0 : feature_read;
        if (state == BT) begin
            for (i = 0; i < 4; i = i + 1) begin
                bt[i]    <= d[i] - d[8+i];
                bt[4+i]  <= d[4+i] + d[8+i];
                bt[8+i]  <= d[8+i] - d[4+i];
                bt[12+i] <= d[4+i] - d[12+i];
            end
        end
        if (state == AT) begin
            for (i = 0; i < 4; i = i + 1) begin
                at_tile[i]   <= m[i] + m[4+i] + m[8+i];
                at_tile[4+i] <= m[4+i] - m[8+i] - m[12+i];
            end
        end
        if (state == A) begin
            result[0] <= at_tile[0] + at_tile[1] + at_tile[2];
            result[1] <= at_tile[1] - at_tile[2] - at_tile[3];
            result[2] <= at_tile[4] + at_tile[5] + at_tile[6];
            result[3] <= at_tile[5] - at_tile[6] - at_tile[7];
        end
    end

    wire signed [47:0] biased = result[pixel[1:0]] + bias_read;
    always @(posedge clk or posedge reset) begin
        if (reset) begin
            state <= IDLE;
            busy <= 0;
            done <= 0;
            output_valid <= 0;
            output_address <= 0;
            output_channel <= 0;
            output_data <= 0;
            input_channel <= 0;
            kernel_channel <= 0;
            tile_x <= 0;
            tile_y <= 0;
            pixel <= 0;
            group_index <= 0;
            group_q <= 0;
            valid_q <= 0;
            last_q <= 0;
        end else begin
            done <= 0;
            output_valid <= 0;
            valid_q <= state == ISSUE;
            last_q <= state == ISSUE && last_issue;
            if (state == ISSUE) group_q <= group_index;
            case (state)
                IDLE: if (start) begin
                    busy <= 1;
                    input_channel <= 0;
                    kernel_channel <= 0;
                    tile_x <= 0;
                    tile_y <= 0;
                    pixel <= 0;
                    group_index <= 0;
                    state <= LOAD;
                end
                LOAD: begin
                    pixel <= pixel + 1'b1;
                    if (pixel == 15) state <= BT;
                end
                BT: state <= B;
                B: begin
                    if (input_channel == IN_CHANNELS-1) begin
                        input_channel <= 0;
                        state <= ISSUE;
                    end else begin
                        input_channel <= input_channel + 1'b1;
                        state <= LOAD;
                    end
                end
                ISSUE: begin
                    group_index <= group_index + 1'b1;
                    if (group_index == GROUPS-1) input_channel <= input_channel + 1'b1;
                    if (last_issue) begin
                        input_channel <= 0;
                        state <= DRAIN;
                    end
                end
                DRAIN: if (retire_valid && retire_last) state <= AT;
                AT: state <= A;
                A: state <= EMIT;
                EMIT: begin
                    output_valid <= 1;
                    output_channel <= kernel_channel;
                    output_address <= (tile_y + pixel[1])*WIDTH + tile_x + pixel[0];
                    if (biased > 48'sd524287) output_data <= 20'sh7ffff;
                    else if (biased < -48'sd524288) output_data <= 20'sh80000;
                    else output_data <= biased[19:0];
                    if (pixel == 3) begin
                        pixel <= 0;
                        if (kernel_channel != OUT_CHANNELS-1) begin
                            kernel_channel <= kernel_channel + 1'b1;
                            state <= ISSUE;
                        end else begin
                            kernel_channel <= 0;
                            if (tile_x == WIDTH-2 && tile_y == HEIGHT-2) begin
                                busy <= 0;
                                done <= 1;
                                state <= IDLE;
                            end else begin
                                if (tile_x == WIDTH-2) begin
                                    tile_x <= 0;
                                    tile_y <= tile_y + 2'd2;
                                end else tile_x <= tile_x + 2'd2;
                                state <= LOAD;
                            end
                        end
                    end else pixel <= pixel + 1'b1;
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
