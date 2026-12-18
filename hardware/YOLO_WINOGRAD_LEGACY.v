`timescale 1ns/1ps

// CONV.v schedule adapted to the raw Conv2d boundary of model.44.conv.
// One pixel read per INPUT cycle; separate BT/B and AT/A stages; one
// registered multiplier, with one result retired per cycle during M.
// The original saved one transformed input tile for both kernels. Here the
// saved tile contains all input channels and is reused by all output channels.
module YOLO_WINOGRAD_LEGACY #(
    parameter integer IN_CHANNELS = 64,
    parameter integer OUT_CHANNELS = 64,
    parameter integer HEIGHT = 40,
    parameter integer WIDTH = 40,
    parameter FEATURE_FILE = "hardware/yolo_layer/model_44_conv/feature_q16.hex",
    parameter WEIGHT_FILE = "hardware/yolo_layer/model_44_conv/winograd_u_q16.hex",
    parameter BIAS_FILE = "hardware/yolo_layer/model_44_conv/bias_q16.hex",
    parameter EXTERNAL_MEMORY = 0
) (
    input clk,
    input reset,
    input start,
    output reg busy,
    output reg done,
    output reg output_valid,
    output reg [(OUT_CHANNELS > 1 ? $clog2(OUT_CHANNELS) : 1)-1:0] output_channel,
    output reg [(HEIGHT*WIDTH > 1 ? $clog2(HEIGHT*WIDTH) : 1)-1:0] output_address,
    output reg signed [19:0] output_data,
    output wire [$clog2(IN_CHANNELS*HEIGHT*WIDTH)-1:0] feature_address,
    input wire signed [19:0] feature_read,
    output wire [$clog2(OUT_CHANNELS*IN_CHANNELS*16)-1:0] weight_address,
    input wire signed [19:0] weight_read,
    output wire [(OUT_CHANNELS > 1 ? $clog2(OUT_CHANNELS) : 1)-1:0] bias_address,
    input wire signed [31:0] bias_read
);
    localparam [2:0] IDLE = 0, INPUT_TILE = 1, BT = 2, B = 3,
                     M = 4, AT = 5, A = 6, EMIT = 7;
    reg [2:0] state;
    reg signed [31:0] input_tile [0:15];
    reg signed [31:0] saved_v [0:IN_CHANNELS*16-1];
    reg signed [47:0] m_acc [0:15];
    reg signed [47:0] at_tile [0:7];
    reg signed [47:0] out_tile [0:3];
    reg signed [51:0] mult_box;
    reg [3:0] mult_coeff;
    reg mult_valid, issued_last;
    reg [3:0] slot;
    integer in_channel, out_channel;
    integer tile_y, tile_x;
    integer i;
    reg signed [47:0] rounded;

    wire signed [31:0] source_y = tile_y * 2 + (slot >> 2) - 1;
    wire signed [31:0] source_x = tile_x * 2 + (slot & 3) - 1;
    assign feature_address = in_channel*HEIGHT*WIDTH + source_y*WIDTH + source_x;
    assign weight_address = (out_channel*IN_CHANNELS+in_channel)*16+slot;
    assign bias_address = out_channel;
    wire signed [19:0] feature_value, weight_value;
    wire signed [31:0] bias_value;
    generate if (EXTERNAL_MEMORY) begin : external_data
        assign feature_value = feature_read;
        assign weight_value = weight_read;
        assign bias_value = bias_read;
    end else begin : fixture_data
        reg signed [19:0] feature_mem [0:IN_CHANNELS*HEIGHT*WIDTH-1];
        reg signed [19:0] weight_u [0:OUT_CHANNELS*IN_CHANNELS*16-1];
        reg signed [31:0] bias_mem [0:OUT_CHANNELS-1];
        initial begin
            $readmemh(FEATURE_FILE, feature_mem);
            $readmemh(WEIGHT_FILE, weight_u);
            $readmemh(BIAS_FILE, bias_mem);
        end
        assign feature_value = feature_mem[feature_address];
        assign weight_value = weight_u[weight_address];
        assign bias_value = bias_mem[bias_address];
    end endgenerate

    function automatic signed [19:0] saturate_q16;
        input signed [47:0] value;
        begin
            if (value > 48'sd524287) saturate_q16 = 20'sh7ffff;
            else if (value < -48'sd524288) saturate_q16 = 20'sh80000;
            else saturate_q16 = value[19:0];
        end
    endfunction

    always @(posedge clk or posedge reset) begin
        if (reset) begin
            state <= IDLE;
            busy <= 0;
            done <= 0;
            output_valid <= 0;
            output_channel <= 0;
            output_address <= 0;
            output_data <= 0;
            slot <= 0;
            in_channel <= 0;
            out_channel <= 0;
            tile_y <= 0;
            tile_x <= 0;
            mult_valid <= 0;
            issued_last <= 0;
            for (i = 0; i < 16; i = i + 1) m_acc[i] <= 0;
        end else begin
            done <= 0;
            output_valid <= 0;
            case (state)
                IDLE: if (start) begin
                    busy <= 1;
                    slot <= 0;
                    in_channel <= 0;
                    out_channel <= 0;
                    tile_y <= 0;
                    tile_x <= 0;
                    state <= INPUT_TILE;
                end
                INPUT_TILE: begin
                    if (source_y < 0 || source_y >= HEIGHT ||
                        source_x < 0 || source_x >= WIDTH)
                        input_tile[slot] <= 0;
                    else
                        input_tile[slot] <= feature_value;
                    slot <= slot + 1'b1;
                    if (slot == 15) state <= BT;
                end
                BT: begin
                    for (i = 0; i < 4; i = i + 1) begin
                        input_tile[i]      <= input_tile[i] - input_tile[8+i];
                        input_tile[4+i]    <= input_tile[4+i] + input_tile[8+i];
                        input_tile[8+i]    <= input_tile[8+i] - input_tile[4+i];
                        input_tile[12+i]   <= input_tile[4+i] - input_tile[12+i];
                    end
                    state <= B;
                end
                B: begin
                    for (i = 0; i < 16; i = i + 4) begin
                        saved_v[in_channel*16+i]   <= input_tile[i] - input_tile[i+2];
                        saved_v[in_channel*16+i+1] <= input_tile[i+1] + input_tile[i+2];
                        saved_v[in_channel*16+i+2] <= input_tile[i+2] - input_tile[i+1];
                        saved_v[in_channel*16+i+3] <= input_tile[i+1] - input_tile[i+3];
                    end
                    if (in_channel == IN_CHANNELS - 1) begin
                        in_channel <= 0;
                        state <= M;
                    end else begin
                        in_channel <= in_channel + 1;
                        state <= INPUT_TILE;
                    end
                end
                M: begin
                    // CONV.v registers the product before rounding it. Retire
                    // to the same coefficient across all input channels.
                    if (mult_valid) begin
                        rounded = ($signed(mult_box) >>> 16) + (mult_box[15] ? 48'sd1 : 48'sd0);
                        m_acc[mult_coeff] <= m_acc[mult_coeff] + rounded;
                    end
                    if (!issued_last) begin
                        mult_box <= saved_v[in_channel*16+slot] * weight_value;
                        mult_coeff <= slot;
                        mult_valid <= 1;
                        slot <= slot + 1'b1;
                        if (slot == 15) begin
                            if (in_channel == IN_CHANNELS - 1) issued_last <= 1;
                            else in_channel <= in_channel + 1;
                        end
                    end else begin
                        // Drain the final registered product before AT.
                        issued_last <= 0;
                        mult_valid <= 0;
                        in_channel <= 0;
                        state <= AT;
                    end
                end
                AT: begin
                    for (i = 0; i < 4; i = i + 1) begin
                        at_tile[i]   <= m_acc[i] + m_acc[4+i] + m_acc[8+i];
                        at_tile[4+i] <= m_acc[4+i] - m_acc[8+i] - m_acc[12+i];
                    end
                    state <= A;
                end
                A: begin
                    out_tile[0] <= at_tile[0] + at_tile[1] + at_tile[2];
                    out_tile[1] <= at_tile[1] - at_tile[2] - at_tile[3];
                    out_tile[2] <= at_tile[4] + at_tile[5] + at_tile[6];
                    out_tile[3] <= at_tile[5] - at_tile[6] - at_tile[7];
                    state <= EMIT;
                end
                EMIT: begin
                    output_valid <= 1;
                    output_channel <= out_channel;
                    output_address <= (tile_y*2 + slot[1]) * WIDTH + tile_x*2 + slot[0];
                    // model.44.conv is before activation in the YOLO graph.
                    output_data <= saturate_q16(out_tile[slot[1:0]] + bias_value);
                    if (slot != 3) slot <= slot + 1'b1;
                    else begin
                        slot <= 0;
                        for (i = 0; i < 16; i = i + 1) m_acc[i] <= 0;
                        if (out_channel < OUT_CHANNELS - 1) begin
                            out_channel <= out_channel + 1;
                            state <= M;
                        end else begin
                            out_channel <= 0;
                            if (tile_x == WIDTH/2 - 1 && tile_y == HEIGHT/2 - 1) begin
                                busy <= 0;
                                done <= 1;
                                state <= IDLE;
                            end else begin
                                if (tile_x == WIDTH/2 - 1) begin
                                    tile_x <= 0;
                                    tile_y <= tile_y + 1;
                                end else tile_x <= tile_x + 1;
                                state <= INPUT_TILE;
                            end
                        end
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
