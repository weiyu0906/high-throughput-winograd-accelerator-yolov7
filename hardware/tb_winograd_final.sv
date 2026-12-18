`timescale 1ns/1ps

module tb_winograd_final #(
    parameter integer LANES = 4,
    parameter integer PIPELINED = 1,
    parameter integer BASELINE = 0 // 1 = direct, 2 = legacy
);
    localparam integer WIDTH = 4, HEIGHT = 4, CHANNELS = 8;
    localparam integer PIXELS = WIDTH * HEIGHT;
    localparam integer OUTPUTS = CHANNELS * PIXELS;
    localparam integer WEIGHTS = BASELINE == 1 ? CHANNELS*CHANNELS*9 : CHANNELS*CHANNELS*16/LANES;
    localparam integer EXPECTED_CYCLES = BASELINE == 1 ? 1 + OUTPUTS*(CHANNELS*9 + 1) :
        1 + (PIXELS/4)*(CHANNELS*18 + CHANNELS*(CHANNELS*16/LANES + 7 + PIPELINED));

    reg clk = 0, reset = 1, start = 0;
    wire busy, done, valid;
    wire [$clog2(CHANNELS)-1:0] channel, bias_address;
    wire [$clog2(PIXELS)-1:0] address;
    wire [$clog2(OUTPUTS)-1:0] feature_address;
    wire [$clog2(WEIGHTS)-1:0] weight_address;
    wire signed [19:0] data;
    reg signed [19:0] features [0:OUTPUTS-1];
    reg [20*LANES-1:0] weights [0:WEIGHTS-1];
    reg signed [31:0] biases [0:CHANNELS-1];
    reg signed [19:0] expected [0:OUTPUTS-1];
    reg signed [19:0] actual [0:OUTPUTS-1];
    reg seen [0:OUTPUTS-1];
    reg signed [19:0] feature_read;
    reg [20*LANES-1:0] weight_read;
    reg signed [31:0] bias_read;

    // Read only when the addresses change. Packed weights put lane 0 in
    // the least significant 20 bits, with consecutive U values above it.
    always @(feature_address) feature_read = features[feature_address];
    always @(weight_address) weight_read = weights[weight_address];
    always @(bias_address) bias_read = biases[bias_address];
    generate if (BASELINE == 1) begin : direct
        YOLO_DIRECT_LAYER #(.EXTERNAL_MEMORY(1), .WIDTH(WIDTH), .HEIGHT(HEIGHT),
            .IN_CHANNELS(CHANNELS), .OUT_CHANNELS(CHANNELS)) dut (
            .clk(clk), .reset(reset), .start(start), .busy(busy), .done(done),
            .output_valid(valid), .output_channel(channel), .output_address(address),
            .output_data(data), .feature_address(feature_address), .feature_read(feature_read),
            .weight_address(weight_address), .weight_read(weight_read),
            .bias_address(bias_address), .bias_read(bias_read));
    end else if (BASELINE == 2) begin : legacy
        YOLO_WINOGRAD_LEGACY #(.EXTERNAL_MEMORY(1), .WIDTH(WIDTH), .HEIGHT(HEIGHT),
            .IN_CHANNELS(CHANNELS), .OUT_CHANNELS(CHANNELS)) dut (
            .clk(clk), .reset(reset), .start(start), .busy(busy), .done(done),
            .output_valid(valid), .output_channel(channel), .output_address(address),
            .output_data(data), .feature_address(feature_address), .feature_read(feature_read),
            .weight_address(weight_address), .weight_read(weight_read),
            .bias_address(bias_address), .bias_read(bias_read));
    end else begin : proposed
        YOLO_WINOGRAD_FINAL #(.LANES(LANES), .PIPELINED(PIPELINED), .WIDTH(WIDTH), .HEIGHT(HEIGHT),
            .IN_CHANNELS(CHANNELS), .OUT_CHANNELS(CHANNELS)) dut (
            .clk(clk), .reset(reset), .start(start), .busy(busy), .done(done),
            .output_valid(valid), .output_channel(channel), .output_address(address),
            .output_data(data), .feature_address(feature_address), .feature_read(feature_read),
            .weight_address(weight_address), .weight_read(weight_read),
            .bias_address(bias_address), .bias_read(bias_read));
    end endgenerate

    integer count = 0;
    integer i, index, cycles;
    time start_time;
    integer oc, ic, coefficient, lane;
    always #5 clk = ~clk;
    initial begin
        // Each output copies the next input channel through a center-tap
        // kernel. Multiples of four keep the Winograd products exact in Q16.
        for (i = 0; i < OUTPUTS; i = i + 1) begin
            features[i] = (i - OUTPUTS/2) * 1024;
            seen[i] = 0;
        end
        for (oc = 0; oc < CHANNELS; oc = oc + 1) begin
            biases[oc] = (oc - CHANNELS/2) * 128;
            ic = (oc + 1) % CHANNELS;
            for (i = 0; i < PIXELS; i = i + 1)
                expected[oc*PIXELS+i] = features[ic*PIXELS+i] + biases[oc];
        end
        for (i = 0; i < WEIGHTS; i = i + 1) begin
            weights[i] = 0;
            if (BASELINE == 1) begin
                oc = i / (CHANNELS*9);
                ic = i / 9 % CHANNELS;
                if (ic == (oc+1) % CHANNELS && i % 9 == 4) weights[i] = 20'sd65536;
            end else begin
                oc = (i*LANES) / (CHANNELS*16);
                ic = (i*LANES) / 16 % CHANNELS;
                for (lane = 0; lane < LANES; lane = lane + 1) begin
                    coefficient = (i*LANES+lane) % 16;
                    if (ic == (oc+1) % CHANNELS)
                        case (coefficient)
                            5, 10: weights[i][20*lane +: 20] = 20'sd16384;
                            6, 9: weights[i][20*lane +: 20] = -20'sd16384;
                            default: weights[i][20*lane +: 20] = 0;
                        endcase
                end
            end
        end
        repeat (3) @(negedge clk);
        start_time = $time;
        reset = 0;
        start = 1;
        @(negedge clk);
        start = 0;
        if (!busy) $fatal(1, "Did not start");
    end
    initial begin
        #((EXPECTED_CYCLES + 10) * 10);
        $fatal(1, "Timeout after %0d outputs", count);
    end
    always @(negedge clk) begin
        if (valid) begin
            if ((^{channel,address,data}) === 1'bx || address >= PIXELS)
                $fatal(1, "Invalid output at cycle %0t", $time);
            index = channel*PIXELS + address;
            if (seen[index] || data !== expected[index])
                $fatal(1, "Duplicate or incorrect output at %0d: got %h expected %h",
                       index, data, expected[index]);
            seen[index] = 1;
            count = count + 1;
        end
        if (done) begin
            cycles = ($time - start_time) / 10;
            if (busy || count != OUTPUTS || cycles != EXPECTED_CYCLES)
                $fatal(1, "Got %0d outputs in %0d cycles, expected %0d in %0d",
                       count, cycles, OUTPUTS, EXPECTED_CYCLES);
            $display("PASS synthetic convolution: %0d bit-identical outputs in %0d cycles", count, cycles);
            $finish;
        end
    end
endmodule
