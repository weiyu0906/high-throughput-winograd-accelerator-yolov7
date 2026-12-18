# Design of a High-Throughput Winograd Accelerator Architecture for YOLOv7

This project takes one convolution from YOLOv7-tiny and asks a practical hardware question: once Winograd reduces the multiplication count, how should the remaining work be scheduled and fed? We implemented and compared a direct convolution, an earlier serial Winograd schedule, and a Winograd core with configurable parallelism and an optional product register.

The four-lane core completed the layer in **7,219,201 RTL cycles**, compared with **59,084,801** for our single-lane direct baseline. That is **8.18× at a common clock**. The comparison includes both the change in dataflow and the increase in MAC lanes. It describes one convolution layer under a zero-wait memory interface. End-to-end detector FPS requires a separate deployment measurement.

## Workload

The target is `model.44.conv` in YOLOv7-tiny at a 640 × 640 image input. The accelerator receives a **64 × 40 × 40** activation tensor and produces a tensor of the same shape. The layer uses a 3 × 3 kernel, stride 1 and one pixel of zero padding. The design returns the convolution output before the model's subsequent activation. The core boundary uses signed 20-bit Q4.16 features, weights and outputs, with a 32-bit bias on the same fractional scale.

## Architecture

Winograd `F(2×2, 3×3)` produces four outputs from a 4 × 4 input tile using 16 elementwise products per input/output channel pair. Direct convolution uses 36 products for those same four positions. The Winograd transforms add their own arithmetic and storage costs, so the multiplication count gives only part of the performance picture.

```mermaid
flowchart LR
    I[Load 4 x 4 tile] --> T[Two input transform stages]
    T --> V[Cache transformed input V]
    V --> M[Coefficient MAC lanes]
    U[Offline transformed weights U] --> M
    M --> Y[Inverse transform]
    Y --> O[Bias, saturation and output]
```

- **Reuse within a tile.** The core transforms each input channel once, then reuses `V` across all 64 output channels. The cache has 64 rows of sixteen 22-bit coefficients. Two guard bits cover the input transform's add/subtract range, so the logical capacity is 22,528 bits.
- **Fold the coefficient work.** Each lane computes one coefficient in each issue group. Lane `l` in group `g` processes coefficient `g × lanes + l`. Four lanes cover the sixteen coefficients in four issue cycles per input channel. Each lane reuses its MAC across groups and keeps a separate 48-bit accumulator for each group.
- **Cut the pipeline after multiplication.** `product_q` captures the signed 42-bit product. The group index, valid flag and last-group flag cross the same boundary. The next stage rounds back to 16 fractional bits and updates the selected accumulator. The controller waits for the last group to retire before starting the inverse transform. This adds one drain cycle per tile and output channel while preserving one issue group per cycle.
- **Accumulate before the inverse transform.** The core sums all input channels in the transformed domain, applies the inverse transform for the output tile, and adds bias and saturation as it emits four samples. The host performs the filter transform `GgGᵀ` ahead of execution.

## Full-layer results

The cycle counts come from functional RTL simulations of the same 102,400-output layer, with each implementation checked against its own fixed-point reference. The resource and timing figures come from Quartus Prime Lite 21.1.1 targeting a Cyclone IV E `EP4CE115F29C7`, seed 1, with virtual data I/O. Fmax is the restricted TimeQuest estimate at the slow 1.2 V, 85 °C corner. The synthesis clock target was 10 ns. The table reports the resulting estimates, including designs that miss that target.

| Configuration | RTL cycles | Fmax estimate (MHz) | Logic elements | M9K blocks | 9-bit multiplier elements |
|---|---:|---:|---:|---:|---:|
| Direct, one MAC | 59,084,801 | 9.31 | 2,152 | 0 | 7 |
| Earlier Winograd schedule, one MAC | 26,854,401 | 46.52 | 42,168 | 0 | 8 |
| Final architecture, one lane, product register off | 26,854,401 | 37.03 | 4,026 | 10 | 7 |
| Final architecture, one lane, product register on | 26,880,001 | 53.54 | 4,015 | 10 | 7 |
| Final architecture, two lanes, product register on | 13,772,801 | 56.88 | 4,900 | 10 | 14 |
| Final architecture, four lanes, product register on | 7,219,201 | 57.87 | 5,081 | 10 | 28 |

**Where the speedup comes from.** Direct convolution to one-lane Winograd accounts for a **2.20×** cycle ratio with one MAC in both builds. That comparison includes the change in arithmetic, buffering and schedule. Within the new architecture, widening from one lane to four with the product register enabled accounts for another **3.72×**. The board resource trade-off is visible in the multiplier count, which rises from 7 to 28 nine-bit elements. This direct RTL is a specific area-oriented baseline whose address logic limits its timing estimate.

**What the pipeline cut buys.** Holding the lane count at one, the extra register raises the estimated Fmax from **37.03 to 53.54 MHz (+44.6%)**. The layer gains 25,600 drain cycles, while estimated compute latency falls from **725.21 to 502.05 ms** using each build's own Fmax. These are core timing estimates. The I/O model and memory traffic matter when integrating the design.

**Feeding four lanes.** The core requests four 20-bit weights per issue cycle. At 50 MHz that is a peak weight feed of **500 MB/s**. A simple model that accumulates a complete group before issuing, with no prefetch, projects 7.22M, 13.77M and 26.88M cycles at 80, 40 and 20 bits per cycle respectively. The current RTL exposes a zero-wait memory interface. An SDRAM controller and buffering system would determine how much of that throughput a deployed system could sustain.

### Numerical and system checks

Across three collected test images, the four-lane core matched its fixed-point Winograd reference for all **307,200 outputs**. Against an independent Q4.16 direct convolution reference the largest absolute difference was **70 LSB**. Fixed-point rounding and saturation are part of this comparison. In a separate integration check on one image, replacing the selected YOLO convolution with either RTL simulation result produced the same three detection boxes, classes and scores. The rest of the detector ran in PyTorch. This test checks the layer handoff and leaves detector accuracy and deployed FPS as separate evaluation questions.

A follow-up Quartus fit for the DE0-Nano's `EP4CE22F17C6` used **5,118 of 22,320 LEs** and **10 of 66 M9K blocks** for the four-lane core. TimeQuest estimated **57.47 MHz**, meeting the 50 MHz constraint with virtual I/O. The direct core used 2,155 LEs and missed 50 MHz, with an estimated Fmax of 10.76 MHz. The follow-up was a core-only fit. A board demonstration still needs the SDRAM and host interfaces.

## Reproduce the public checks

With Python 3.10+ and Icarus Verilog (`iverilog` and `vvp`) on `PATH`, run this from the repository root:

```sh
python scripts/check_rtl.py
```

The testbench generates its own 4 × 4, eight-channel fixture using signed features, per-channel biases and center-tap filters. It checks all 128 outputs, output addresses, and cycle counts in each of the six builds. The four-lane case should finish in **1,857 cycles**. This small fixture verifies the published RTL without a checkpoint or dataset. The full-layer numbers above come from the original trained-model workload.

On Windows with Quartus Prime Lite installed, synthesize the four-lane core with:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\synthesize_winograd_final.ps1 -Designs pipe4
```

Use `-Quartus` to pass the path to `quartus_sh.exe` if it is installed elsewhere. Reports go under `outputs/winograd_final/quartus/`. This build targets the Cyclone IV E device used in the main comparison and exposes the same virtual data ports.

## Source files

| File | Role |
|---|---|
| [`hardware/YOLO_WINOGRAD_FINAL.v`](hardware/YOLO_WINOGRAD_FINAL.v) | Configurable Winograd datapath, transform cache and control |
| [`hardware/YOLO_WINOGRAD_LEGACY.v`](hardware/YOLO_WINOGRAD_LEGACY.v) | Earlier Winograd schedule adapted to the same layer |
| [`hardware/YOLO_DIRECT_LAYER.v`](hardware/YOLO_DIRECT_LAYER.v) | Single-MAC spatial convolution baseline |
| [`hardware/tb_winograd_final.sv`](hardware/tb_winograd_final.sv) | Self-contained synthetic functional and cycle check |

## References

- Andrew Lavin and Scott Gray, [Fast Algorithms for Convolutional Neural Networks](https://openaccess.thecvf.com/content_cvpr_2016/html/Lavin_Fast_Algorithms_for_CVPR_2016_paper.html), CVPR 2016. Source of the Winograd transforms and channel reduction.
- Chien-Yao Wang, Alexey Bochkovskiy and Hong-Yuan Mark Liao, [YOLOv7: Trainable Bag-of-Freebies Sets New State-of-the-Art for Real-Time Object Detectors](https://arxiv.org/abs/2207.02696), CVPR 2023. Source of the detector architecture.
- Liqiang Lu et al., [Evaluating Fast Algorithms for Convolutional Neural Networks on FPGAs](https://doi.org/10.1109/FCCM.2017.64), FCCM 2017. Their neighboring-tile line buffers and channel-parallel PEs are useful points of comparison for our tile cache and coefficient lanes.
- Abhinav Podili, Chi Zhang and Viktor Prasanna, [Fast and Efficient Implementation of Convolutional Neural Networks on FPGA](https://doi.org/10.1109/ASAP.2017.7995253), ASAP 2017. The memory layout and pooling schedule illustrate system costs outside our layer boundary.
