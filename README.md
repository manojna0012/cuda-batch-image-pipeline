# CUDA Batch Image Enhancement and Edge Detection Pipeline

GPU Specialization Capstone Project – *CUDA at Scale for the Enterprise*

## Overview

This program processes a whole folder of images on an NVIDIA GPU. Every
image is converted to grayscale and then passed through a configurable chain
of operations:

| Operation  | Implementation | GPU technique |
|------------|----------------|---------------|
| `gray`     | custom CUDA kernel (always first) | one thread per pixel, integer BT.601 luma |
| `blur`     | custom CUDA kernels | separable Gaussian; weights in `__constant__` memory; horizontal pass uses a **shared-memory tile with halo** |
| `box`      | **NPP library** (`nppiFilterBoxBorder_8u_C1R`) | library call on the same device buffers |
| `sobel`    | custom CUDA kernel | 3×3 stencil, gradient magnitude |
| `equalize` | three custom CUDA kernels | **shared-memory histogram with atomics**, single-block **parallel prefix sum (Hillis–Steele scan)** to build the LUT, LUT applied from shared memory |

For every image the program also runs an equivalent single-threaded CPU
implementation, checks the GPU output stage by stage, and reports the
speedup. Timings come from CUDA events, and every run writes a CSV file, a
summary and before/after images, so the results can be checked.

The default data set is the USC-SIPI *Aerials* volume (38 aerial photos, up
to 2250×2250). A built-in synthetic image generator is used for a
large-data stress test (e.g. twelve 4096×4096 images ≈ 200 megapixels).

## Code Organization

```
bin/                 Compiled executable (bin/gpu_pipeline.exe, created by make)
data/                Input images. data/download_data.sh fetches SIPI volumes
lib/                 (empty) – no third-party libraries need vendoring
src/
  main.cc            Program entry: batch loop, validation, CSV/summary output
  cli_options.*      Command-line parsing and --help text
  gpu_pipeline.*     Device buffer management, stage chaining, CUDA-event timing
  gpu_kernels.*      CUDA kernels and the NPP box-filter call
  cpu_reference.*    CPU versions of every operation (validation + speedup)
  image_io.*         Image loading/saving (OpenCV, I/O only) + synthetic images
  filter_common.*    Constants and math shared by the CPU and GPU code
results/             Small committed copy of a real run (log, CSVs, sample images)
docs/                Project description and presentation script
Makefile             Build rules (make build / run / clean / lint)
run.sh               Builds and runs the three demonstration scenarios
package_artifacts.sh Packs output/ into proof_of_execution.tar.gz, refreshes results/
INSTALL              Installation instructions
```

## Building and Running

Requirements: CUDA Toolkit 11+ (nvcc, NPP), a C++17 host compiler, OpenCV 4
development files, and `pkg-config`. These are already installed in the
Coursera lab. See `INSTALL` for other systems.

```bash
data/download_data.sh          # optional: 38 SIPI aerial images (~86 MB)
make build                     # -> bin/gpu_pipeline.exe
./run.sh                       # runs all three demos, log in output/run_log.txt
./package_artifacts.sh         # -> proof_of_execution.tar.gz and results/
```

`./run.sh` runs:

1. **Edge detection** – `--ops blur,sobel` on every image under `data/`.
2. **Contrast enhancement** – `--ops equalize --save-steps` on every image.
3. **Stress test** – twelve synthetic 4096×4096 images through
   `blur,box,sobel,equalize` (`./run.sh --quick` uses three 1024×1024 images).

### Command-line interface

```
./bin/gpu_pipeline.exe [options]

  --input DIR          Folder searched recursively for png/jpg/tif/bmp/pgm/ppm
                       ('none' = synthetic only). Default: data
  --output DIR         Folder for results. Default: output
  --ops LIST           Chain of blur, box, sobel, equalize. Default: blur,sobel
  --sigma F            Gaussian sigma (0 < F <= 5). Default: 1.5
  --box-size N         Odd NPP box size 1..31. Default: 5
  --synthetic N        Also generate N synthetic images
  --synthetic-size N   Synthetic image edge length. Default: 2048
  --max-images N       Process at most N files (0 = all)
  --max-saved N        Save images for only the first N inputs (-1 = all)
  --save-steps         Also save every intermediate stage
  --no-compare-cpu     Skip CPU validation (pure GPU throughput run)
  --cpu-only           Run only the CPU implementation
  --device N           CUDA device index. Default: 0
  -h, --help           Show help
```

Examples:

```bash
# Sharper edges from a stronger blur, on the first 10 images only
./bin/gpu_pipeline.exe --ops blur,sobel --sigma 2.5 --max-images 10

# Library vs. custom kernel: NPP box filter followed by equalization
./bin/gpu_pipeline.exe --ops box,equalize --box-size 9 --output output/npp

# Pure GPU throughput on 50 synthetic 4K images, saving none
./bin/gpu_pipeline.exe --input none --synthetic 50 --synthetic-size 4096 \
    --no-compare-cpu --max-saved 0
```

The exit code is 0 on success, 1 on errors (bad arguments, CUDA failures),
and 2 if any GPU stage differs from the CPU by more than 1 gray level.

### Output files

For each run, the `--output` folder contains:

* `NNN_<name>_before.png` – the input image
* `NNN_<name>_after_gray-<ops>.png` – the final result
* `NNN_<name>_stepK_<op>.png` – each intermediate stage (with `--save-steps`)
* `timings.csv` – per image: size, upload, each stage, download, GPU total,
  CPU time, speedup, maximum CPU/GPU difference, PASS/FAIL
* `summary.txt` – totals, throughput (megapixels/s) and overall speedup

## Design Notes

* **One allocation, many images.** Device buffers are allocated once and
  grown only when a larger image arrives, so the batch loop does no
  `cudaMalloc`/`cudaFree`.
* **Ping-pong buffers.** Operations alternate between two grayscale device
  buffers, so any chain runs without extra copies to the host.
* **Fair timing.** A warm-up image is processed first, so CUDA context and
  module loading are not counted. Every stage is timed with CUDA events.
  Intermediate images copied back for validation are excluded from the
  timings.
* **Per-stage validation.** Each GPU stage is compared with the CPU version
  run on the *GPU's own previous stage*, so any mismatch points to exactly
  one kernel. The tolerance is ±1 gray level: GPU floating point may use
  fused multiply-add, and NPP's rounding may differ slightly from the CPU
  version.
* **Style.** The code follows the Google C++ Style Guide and passes `cpplint`
  (`make lint`).

## Troubleshooting

* *"no kernel image is available for execution on the device"*: build for
  your GPU explicitly, e.g. `make clean build GENCODE="-arch=sm_75"`.
* *Host compiler not supported by nvcc*: `make HOST_COMPILER=g++-12`.
* *No images found*: run `data/download_data.sh`, copy images into `data/`,
  or use `--synthetic N`.
