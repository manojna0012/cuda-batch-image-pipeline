// Copyright 2026 Manojna Reddy Kamaram
//
// Host-side launchers for the hand-written CUDA kernels and the NPP box
// filter. All pointers prefixed with `d_` are device pointers to tightly
// packed (pitch == width) row-major buffers. Launches are asynchronous on
// the default stream; callers check cudaGetLastError() afterwards.

#ifndef SRC_GPU_KERNELS_H_
#define SRC_GPU_KERNELS_H_

#include <cstdint>
#include <vector>

namespace gpu_pipeline {

// BGR (3 bytes per pixel) to 8-bit luma.
void LaunchBgrToGray(const uint8_t* d_bgr, uint8_t* d_gray, int width,
                     int height);

// Copies Gaussian weights (from MakeGaussianWeights) to constant memory.
// Must be called before LaunchGaussianBlur. Returns false on CUDA error.
bool UploadGaussianWeights(const std::vector<float>& weights);

// Separable Gaussian blur. The horizontal pass uses a shared-memory tile;
// `d_temp` must hold width * height floats.
void LaunchGaussianBlur(const uint8_t* d_input, float* d_temp,
                        uint8_t* d_output, int width, int height, int radius);

// Sobel gradient magnitude.
void LaunchSobel(const uint8_t* d_input, uint8_t* d_output, int width,
                 int height);

// Histogram equalization: shared-memory histogram, parallel prefix-sum
// lookup-table build, then LUT application. `d_histogram` must hold 256
// unsigned ints and `d_lut` 256 bytes.
void LaunchEqualize(const uint8_t* d_input, uint8_t* d_output,
                    unsigned int* d_histogram, uint8_t* d_lut, int width,
                    int height);

// NPP library box filter (nppiFilterBoxBorder_8u_C1R) with a
// box_size x box_size mask and replicate borders. Returns false if NPP
// reports an error.
bool LaunchNppBoxFilter(const uint8_t* d_input, uint8_t* d_output, int width,
                        int height, int box_size);

}  // namespace gpu_pipeline

#endif  // SRC_GPU_KERNELS_H_
