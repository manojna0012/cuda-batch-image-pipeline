# Presentation / Demo Script (target: 7–8 minutes)

The rubric needs **at least 5 minutes** and gives full marks for "an
interesting demonstration or details about next steps". Record your screen
(OBS, Zoom or Loom) with the Coursera lab open, then upload the video to
YouTube (unlisted) or Google Drive (anyone with the link) and put the link
in your README and submission.

---

## 1. Intro – 0:00–0:45
**Show:** the GitHub repository page (README at the top).

> "Hi, I'm Mano. My capstone is a CUDA batch image processing pipeline. It
> takes a folder of images, in my case 38 aerial photos from the USC-SIPI
> database plus some very large synthetic images, and runs grayscale
> conversion, Gaussian blur, an NPP box filter, Sobel edge detection and
> histogram equalization on the GPU. Every result is checked against a CPU
> implementation and timed."

## 2. Goals – 0:45–1:30
**Show:** the README table of operations.

> "I had three goals. First, process many images in one run, not just one.
> Second, write my own kernels that use the GPU techniques from the course:
> constant memory, shared-memory tiling, atomics and a parallel scan. Third,
> compare a hand-written kernel with a library call, using NPP for the box
> filter."

## 3. Code walkthrough – 1:30–4:00
**Show:** `src/gpu_kernels.cu`, then `src/gpu_pipeline.cu`.

- `GaussianRowKernel`: "Each block loads its row segment plus a halo
  into shared memory, so each pixel comes from global memory once per block.
  Note that threads outside the image still help load the tile and reach
  `__syncthreads()` before returning."
- `HistogramKernel` + `EqualizationLutKernel`: "Per-block histograms with
  shared-memory atomics, merged into global memory. Then one block of 256
  threads does a Hillis–Steele scan to get the CDF and builds the lookup
  table."
- `LaunchNppBoxFilter`: "The library version is one call on the same
  device buffers."
- `GpuPipeline::Process`: "Buffers are allocated once and reused for every
  image. Stages alternate between two device buffers, and each stage is
  timed with CUDA events."
- `src/main.cc` `ValidateAgainstCpu`: "Each GPU stage is checked against the
  CPU version run on the GPU's previous output, so a mismatch points to one
  kernel."

## 4. Live demo – 4:00–6:15
**Show:** the lab terminal.

```bash
./bin/gpu_pipeline.exe --help
./run.sh --quick                 # or show the log from the full ./run.sh
cat output/edges/summary.txt
head output/stress/timings.csv
```
Then open 2–3 `*_before.png` / `*_after_*.png` pairs side by side (an
aerial image after edge detection, and one after equalization).

> "Here's an aerial image before and after blur plus Sobel. The roads and
> buildings stand out clearly. Here's the equalized version, which has much
> more contrast. The summary shows [X] megapixels in [Y] ms on the GPU,
> about [Z] times faster than the CPU, and every image passed validation."

Optionally change a parameter live, e.g. `--sigma 3`, and show that the
edges get thicker.

## 5. Challenges and lessons – 6:15–7:15
**Show:** `docs/project_description.md` or a slide.

- Comparing only final images hid where differences came from, so I moved
  to per-stage validation.
- ±1 rounding differences come from FMA on the GPU and NPP's rounding. I
  used integer math where results had to match exactly.
- Warm-up runs, plus reporting kernel time and copy time separately. For
  light operations, the transfers dominate.

## 6. Next steps and close – 7:15–8:00
> "Next I'd overlap copies and kernels with CUDA streams and pinned memory,
> so several images are in flight at once. I'd also try this on medical
> images, such as contrast enhancement for X-rays, which ties into my
> Computing for Medicine course. Thanks for watching!"
