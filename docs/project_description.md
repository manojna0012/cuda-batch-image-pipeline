# Code Project Description (paste into the Coursera text box)

> Replace every `[ ]` placeholder with the numbers from your own
> `output/*/summary.txt` after running `./run.sh` in the lab.

**Project:** CUDA Batch Image Enhancement and Edge Detection Pipeline

**Goal.** I wanted a program that shows what the course is about: running
image processing on the GPU across a whole data set, not just one image. The
program takes a folder of images (I used the 38 USC-SIPI aerial photographs,
plus synthetic 4096×4096 images for a stress test), converts each to
grayscale, and runs a chain of operations chosen on the command line:
Gaussian blur, an NPP box filter, Sobel edge detection and histogram
equalization. Every result is checked against a CPU implementation and
timed with CUDA events.

**What I implemented.** Most of the GPU work is in my own CUDA kernels; one
operation uses the NPP library, so I could compare the two approaches:

- *Gaussian blur*: a separable filter. The weights live in constant memory.
  The horizontal pass loads each block's row segment plus a halo into a
  shared-memory tile, so each pixel is read from global memory once per block
  instead of 2r+1 times. The vertical pass relies on coalesced reads across
  columns.
- *Sobel*: a 3×3 stencil that computes the gradient magnitude.
- *Histogram equalization*: three kernels. The first builds per-block
  histograms with shared-memory atomics and merges them into a global
  histogram. The second is a single block that runs a Hillis–Steele prefix
  sum to turn the histogram into a CDF and lookup table. The third applies
  the table from shared memory.
- *Box filter*: `nppiFilterBoxBorder_8u_C1R` from NPP, called on the same
  device buffers.

Device buffers are allocated once and reused for every image. Operations
alternate between two buffers, so a chain of any length needs no host round
trips. The CLI controls the input and output folders, the operation chain,
the filter parameters, synthetic data, how many images to save, and whether
to validate on the CPU.

**Results.** On the lab GPU ([GPU name]), the edge-detection run processed
[N] aerial images ([X] megapixels) with a total GPU time of [Y] ms including
transfers, a [Z]× speedup over the single-threaded CPU version. The stress
test pushed [12 × 16.8 = 201] megapixels through the full four-stage chain at
[T] MP/s of kernel throughput. Every stage of every image matched the CPU
version within one gray level.

**Challenges and lessons learned.**
1. *Validating a pipeline.* Comparing only the final images doesn't work
   well, because histogram equalization amplifies a one-level rounding
   difference from an earlier stage into what looks like a bug. Instead I
   compare each GPU stage with the CPU version run on the GPU's own previous
   output, which pins any mismatch to a single kernel.
2. *Floating-point differences are expected.* The GPU contracts
   multiply–add into FMA instructions, and NPP rounds slightly differently
   from my CPU box filter. Both cause ±1 differences, so I used integer math
   where exact matching mattered (luma, LUT construction) and a documented
   tolerance elsewhere.
3. *Timing honestly.* The first kernel launch includes CUDA context and
   module loading, so I process a warm-up image first. I also report kernel
   time and time including copies separately. For cheap operations, the
   PCIe transfer costs more than the computation [check this against your
   CSV], which is why keeping the whole chain on the device matters.
4. *Shared memory needs care at image borders.* Threads outside the image
   still have to help load the tile and reach `__syncthreads()` before they
   exit. Otherwise the kernel can deadlock or read garbage.

**Next steps.** Overlap transfers with computation by using CUDA streams and
pinned host memory to pipeline several images at once. Use NPP or cuFFT
versions of the large-radius filters. Apply the same pipeline to medical
images (for example X-ray contrast enhancement before edge detection), which
links to my Computing for Medicine coursework.
