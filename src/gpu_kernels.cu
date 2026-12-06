// Copyright 2026 Manojna Reddy Kamaram

#include "src/gpu_kernels.h"

#include <cuda_runtime.h>
#include <npp.h>

#include <cstdint>
#include <vector>

#include "src/filter_common.h"

namespace gpu_pipeline {
namespace {

// 2-D block shape for image kernels (32 wide keeps global loads coalesced).
constexpr int kBlockX = 32;
constexpr int kBlockY = 8;
// 1-D block size for the histogram and LUT kernels.
constexpr int kThreads1d = 256;
// Cap on blocks for grid-stride loops (plenty to fill any current GPU).
constexpr int kMaxGridBlocks = 1024;

__constant__ float c_gaussian_weights[2 * kMaxGaussianRadius + 1];

__device__ __forceinline__ int DeviceClamp(int i, int size) {
  return i < 0 ? 0 : (i >= size ? size - 1 : i);
}

__device__ __forceinline__ uint8_t RoundToByte(float value) {
  const int rounded = static_cast<int>(value + 0.5f);
  return static_cast<uint8_t>(rounded < 0 ? 0 : (rounded > 255 ? 255
                                                                 : rounded));
}

dim3 GridFor(int width, int height) {
  return dim3((width + kBlockX - 1) / kBlockX,
              (height + kBlockY - 1) / kBlockY);
}

int GridStrideBlocks(size_t count) {
  const size_t blocks = (count + kThreads1d - 1) / kThreads1d;
  return blocks > kMaxGridBlocks ? kMaxGridBlocks : static_cast<int>(blocks);
}

__global__ void BgrToGrayKernel(const uint8_t* __restrict__ bgr,
                                uint8_t* __restrict__ gray, int width,
                                int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  const size_t i = static_cast<size_t>(y) * width + x;
  const int b = bgr[3 * i];
  const int g = bgr[3 * i + 1];
  const int r = bgr[3 * i + 2];
  // Same integer formula as LumaFromBgr() on the CPU.
  gray[i] = static_cast<uint8_t>((114 * b + 587 * g + 299 * r + 500) / 1000);
}

// Horizontal Gaussian pass. Each block stages its row segment plus a
// `radius`-wide halo on both sides in shared memory, so every input pixel
// is read from global memory once per block instead of 2 * radius + 1 times.
__global__ void GaussianRowKernel(const uint8_t* __restrict__ input,
                                  float* __restrict__ output, int width,
                                  int height, int radius) {
  __shared__ float tile[kBlockY][kBlockX + 2 * kMaxGaussianRadius];
  const int x = blockIdx.x * kBlockX + threadIdx.x;
  const int y = blockIdx.y * kBlockY + threadIdx.y;
  const int row = y < height ? y : height - 1;
  const int tile_start = blockIdx.x * kBlockX - radius;
  const int tile_width = kBlockX + 2 * radius;
  for (int i = threadIdx.x; i < tile_width; i += kBlockX) {
    tile[threadIdx.y][i] =
        input[static_cast<size_t>(row) * width +
              DeviceClamp(tile_start + i, width)];
  }
  __syncthreads();
  if (x >= width || y >= height) return;
  float sum = 0.0f;
  for (int k = -radius; k <= radius; ++k) {
    sum += c_gaussian_weights[k + radius] *
           tile[threadIdx.y][threadIdx.x + radius + k];
  }
  output[static_cast<size_t>(y) * width + x] = sum;
}

// Vertical Gaussian pass. Neighbouring threads read neighbouring columns,
// so these global reads are coalesced.
__global__ void GaussianColumnKernel(const float* __restrict__ input,
                                     uint8_t* __restrict__ output, int width,
                                     int height, int radius) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  float sum = 0.0f;
  for (int k = -radius; k <= radius; ++k) {
    sum += c_gaussian_weights[k + radius] *
           input[static_cast<size_t>(DeviceClamp(y + k, height)) * width + x];
  }
  output[static_cast<size_t>(y) * width + x] = RoundToByte(sum);
}

__global__ void SobelKernel(const uint8_t* __restrict__ input,
                            uint8_t* __restrict__ output, int width,
                            int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  int p[3][3];
  for (int dy = -1; dy <= 1; ++dy) {
    const size_t row = static_cast<size_t>(DeviceClamp(y + dy, height)) *
                       width;
    for (int dx = -1; dx <= 1; ++dx) {
      p[dy + 1][dx + 1] = input[row + DeviceClamp(x + dx, width)];
    }
  }
  const int gx = (p[0][2] + 2 * p[1][2] + p[2][2]) -
                 (p[0][0] + 2 * p[1][0] + p[2][0]);
  const int gy = (p[2][0] + 2 * p[2][1] + p[2][2]) -
                 (p[0][0] + 2 * p[0][1] + p[0][2]);
  const float magnitude = sqrtf(static_cast<float>(gx * gx + gy * gy));
  output[static_cast<size_t>(y) * width + x] = RoundToByte(magnitude);
}

// Builds a per-block histogram in shared memory (fast shared atomics), then
// merges it into the global histogram with one atomic per non-empty bin.
__global__ void HistogramKernel(const uint8_t* __restrict__ input,
                                size_t count, unsigned int* histogram) {
  __shared__ unsigned int local[kNumLevels];
  for (int i = threadIdx.x; i < kNumLevels; i += blockDim.x) local[i] = 0;
  __syncthreads();
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += stride) {
    atomicAdd(&local[input[i]], 1u);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < kNumLevels; i += blockDim.x) {
    if (local[i] != 0) atomicAdd(&histogram[i], local[i]);
  }
}

// Single block of 256 threads: Hillis-Steele inclusive scan of the
// histogram gives the CDF, which is mapped to the equalization LUT using
// the same integer rounding as CpuEqualize().
__global__ void EqualizationLutKernel(const unsigned int* histogram,
                                      uint8_t* lut) {
  __shared__ unsigned int cdf[kNumLevels];
  __shared__ unsigned int cdf_min;
  const int t = threadIdx.x;
  cdf[t] = histogram[t];
  __syncthreads();
  for (int offset = 1; offset < kNumLevels; offset *= 2) {
    const unsigned int addend = t >= offset ? cdf[t - offset] : 0;
    __syncthreads();
    cdf[t] += addend;
    __syncthreads();
  }
  if (t == 0) {
    cdf_min = 0;
    for (int i = 0; i < kNumLevels; ++i) {
      if (cdf[i] > 0) {
        cdf_min = cdf[i];
        break;
      }
    }
  }
  __syncthreads();
  const unsigned int total = cdf[kNumLevels - 1];
  if (total == cdf_min) {
    lut[t] = static_cast<uint8_t>(t);
  } else if (cdf[t] < cdf_min) {
    lut[t] = 0;
  } else {
    const unsigned long long denominator = total - cdf_min;  // NOLINT
    const unsigned long long numerator =                      // NOLINT
        static_cast<unsigned long long>(cdf[t] - cdf_min) * 255 +  // NOLINT
        denominator / 2;
    lut[t] = static_cast<uint8_t>(numerator / denominator);
  }
}

__global__ void ApplyLutKernel(const uint8_t* __restrict__ input,
                               uint8_t* __restrict__ output, size_t count,
                               const uint8_t* __restrict__ lut) {
  __shared__ uint8_t local_lut[kNumLevels];
  for (int i = threadIdx.x; i < kNumLevels; i += blockDim.x) {
    local_lut[i] = lut[i];
  }
  __syncthreads();
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += stride) {
    output[i] = local_lut[input[i]];
  }
}

}  // namespace

void LaunchBgrToGray(const uint8_t* d_bgr, uint8_t* d_gray, int width,
                     int height) {
  BgrToGrayKernel<<<GridFor(width, height), dim3(kBlockX, kBlockY)>>>(
      d_bgr, d_gray, width, height);
}

bool UploadGaussianWeights(const std::vector<float>& weights) {
  return cudaMemcpyToSymbol(c_gaussian_weights, weights.data(),
                            weights.size() * sizeof(float)) == cudaSuccess;
}

void LaunchGaussianBlur(const uint8_t* d_input, float* d_temp,
                        uint8_t* d_output, int width, int height, int radius) {
  const dim3 grid = GridFor(width, height);
  const dim3 block(kBlockX, kBlockY);
  GaussianRowKernel<<<grid, block>>>(d_input, d_temp, width, height, radius);
  GaussianColumnKernel<<<grid, block>>>(d_temp, d_output, width, height,
                                        radius);
}

void LaunchSobel(const uint8_t* d_input, uint8_t* d_output, int width,
                 int height) {
  SobelKernel<<<GridFor(width, height), dim3(kBlockX, kBlockY)>>>(
      d_input, d_output, width, height);
}

void LaunchEqualize(const uint8_t* d_input, uint8_t* d_output,
                    unsigned int* d_histogram, uint8_t* d_lut, int width,
                    int height) {
  const size_t count = static_cast<size_t>(width) * height;
  cudaMemsetAsync(d_histogram, 0, kNumLevels * sizeof(unsigned int));
  const int blocks = GridStrideBlocks(count);
  HistogramKernel<<<blocks, kThreads1d>>>(d_input, count, d_histogram);
  EqualizationLutKernel<<<1, kNumLevels>>>(d_histogram, d_lut);
  ApplyLutKernel<<<blocks, kThreads1d>>>(d_input, d_output, count, d_lut);
}

bool LaunchNppBoxFilter(const uint8_t* d_input, uint8_t* d_output, int width,
                        int height, int box_size) {
  const NppiSize size = {width, height};
  const NppiPoint offset = {0, 0};
  const NppiSize mask = {box_size, box_size};
  const NppiPoint anchor = {box_size / 2, box_size / 2};
  const NppStatus status = nppiFilterBoxBorder_8u_C1R(
      d_input, width, size, offset, d_output, width, size, mask, anchor,
      NPP_BORDER_REPLICATE);
  return status >= NPP_NO_ERROR;  // Positive values are warnings only.
}

}  // namespace gpu_pipeline
