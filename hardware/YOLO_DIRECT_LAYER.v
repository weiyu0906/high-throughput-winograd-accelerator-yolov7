`timescale 1ns/1ps

// Single-multiplier direct 3x3 convolution baseline for the same exported
// YOLOv7 layer consumed by YOLO_WINOGRAD_LAYER.
module YOLO_DIRECT_LAYER #(
    parameter integer IN_CHANNELS = 64,
    parameter integer OUT_CHANNELS = 64,
    parameter integer HEIGHT = 40,
    parameter integer WIDTH = 40,
    parameter FEATURE_FILE = "hardware/yolo_layer/model_44_conv/feature_q16.hex",
    parameter WEIGHT_FILE = "hardware/yolo_layer/model_44_conv/weight_q16.hex",
    parameter BIAS_FILE = "hardware/yolo_layer/model_44_conv/bias_q16.hex",
    parameter EXTERNAL_MEMORY = 0
) (
    input clk,
    input reset,
    input start,
    output reg busy,
    output reg done,
    output reg output_valid,
    output reg [$clog2(OUT_CHANNELS)-1:0] output_channel,
    output reg [$clog2(HEIGHT*WIDTH)-1:0] output_address,
    output reg signed [19:0] output_data,
    output wire [$clog2(IN_CHANNELS*HEIGHT*WIDTH)-1:0] feature_address,
    input wire signed [19:0] feature_read,
    output wire [$clog2(OUT_CHANNELS*IN_CHANNELS*9)-1:0] weight_address,
    input wire signed [19:0] weight_read,
    output wire [$clog2(OUT_CHANNELS)-1:0] bias_address,
    input wire signed [31:0] bias_read
);
    localparam [1:0] IDLE = 0, MAC = 1, EMIT = 2;
    localparam integer TERMS = IN_CHANNELS * 9;
    reg [1:0] state;
    reg signed [47:0] accumulator;

    integer out_channel;
    integer out_y;
    integer out_x;
    integer term;
    reg signed [39:0] product;
    reg signed [39:0] product_q16;
    reg signed [47:0] sum_with_bias;

    wire signed [31:0] source_y = out_y + (term % 9) / 3 - 1;
    wire signed [31:0] source_x = out_x + term % 3 - 1;
    assign feature_address = (term / 9)*HEIGHT*WIDTH + source_y*WIDTH + source_x;
    assign weight_address = out_channel*TERMS + term;
    assign bias_address = out_channel;
    wire signed [19:0] feature_value, weight_value;
    wire signed [31:0] bias_value;
    generate if (EXTERNAL_MEMORY) begin : external_data
        assign feature_value = feature_read;
        assign weight_value = weight_read;
        assign bias_value = bias_read;
    end else begin : fixture_data
        reg signed [19:0] feature_mem [0:IN_CHANNELS*HEIGHT*WIDTH-1];
        reg signed [19:0] weight_mem [0:OUT_CHANNELS*IN_CHANNELS*9-1];
        reg signed [31:0] bias_mem [0:OUT_CHANNELS-1];
        initial begin
            $readmemh(FEATURE_FILE, feature_mem);
            $readmemh(WEIGHT_FILE, weight_mem);
            $readmemh(BIAS_FILE, bias_mem);
        end
        assign feature_value = feature_mem[feature_address];
        assign weight_value = weight_mem[weight_address];
        assign bias_value = bias_mem[bias_address];
    end endgenerate

    always @(posedge clk or posedge reset) begin
        if (reset) begin
            state <= IDLE;
            busy <= 0;
            done <= 0;
            output_valid <= 0;
            output_channel <= 0;
            output_address <= 0;
            output_data <= 0;
            accumulator <= 0;
            out_channel <= 0;
            out_y <= 0;
            out_x <= 0;
            term <= 0;
        end else begin
            done <= 0;
            output_valid <= 0;
            case (state)
                IDLE: begin
                    busy <= 0;
                    if (start) begin
                        busy <= 1;
                        out_channel <= 0;
                        out_y <= 0;
                        out_x <= 0;
                        term <= 0;
                        accumulator <= 0;
                        state <= MAC;
                    end
                end
                MAC: begin
                    if (source_y < 0 || source_y >= HEIGHT ||
                        source_x < 0 || source_x >= WIDTH)
                        product = 0;
                    else
                        product = feature_value * weight_value;
                    product_q16 = product >>> 16;
                    if (product[15]) product_q16 = product_q16 + 1'b1;
                    accumulator <= accumulator + product_q16;
                    if (term == TERMS - 1) state <= EMIT;
                    else term <= term + 1;
                end
                EMIT: begin
                    sum_with_bias = accumulator + bias_value;
                    output_valid <= 1;
                    output_channel <= out_channel;
                    output_address <= out_y * WIDTH + out_x;
                    if (sum_with_bias > 48'sd524287)
                        output_data <= 20'sd524287;
                    else if (sum_with_bias < -48'sd524288)
                        output_data <= -20'sd524288;
                    else output_data <= sum_with_bias[19:0];

                    term <= 0;
                    accumulator <= 0;
                    if (out_x < WIDTH - 1) begin
                        out_x <= out_x + 1;
                        state <= MAC;
                    end else begin
                        out_x <= 0;
                        if (out_y < HEIGHT - 1) begin
                            out_y <= out_y + 1;
                            state <= MAC;
                        end else begin
                            out_y <= 0;
                            if (out_channel < OUT_CHANNELS - 1) begin
                                out_channel <= out_channel + 1;
                                state <= MAC;
                            end else begin
                                out_channel <= 0;
                                busy <= 0;
                                done <= 1;
                                state <= IDLE;
                            end
                        end
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
