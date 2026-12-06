// Copyright 2026 Manojna Reddy Kamaram
//
// Straightforward single-threaded CPU versions of every GPU operation.
// They are used to validate the GPU output and to measure the speedup.

#ifndef SRC_CPU_REFERENCE_H_
#define SRC_CPU_REFERENCE_H_

#include "src/filter_common.h"
#include "src/image_io.h"

namespace gpu_pipeline {

// Converts BGR to 8-bit luma using LumaFromBgr().
void CpuBgrToGray(const ColorImage& input, GrayImage* output);

// Separable Gaussian blur with replicate borders.
void CpuGaussianBlur(const GrayImage& input, float sigma, GrayImage* output);

// Box (mean) filter of size box_size x box_size with replicate borders.
// This mirrors nppiFilterBoxBorder_8u_C1R; rounding may differ by 1.
void CpuBoxFilter(const GrayImage& input, int box_size, GrayImage* output);

// Sobel gradient magnitude, rounded and clamped to [0, 255].
void CpuSobel(const GrayImage& input, GrayImage* output);

// Global histogram equalization.
void CpuEqualize(const GrayImage& input, GrayImage* output);

// Applies one operation; `sigma` and `box_size` are used where relevant.
void CpuApply(Operation op, const GrayImage& input, float sigma, int box_size,
              GrayImage* output);

// Returns the largest absolute per-pixel difference between two images
// of equal size, or 255 if the sizes differ.
int MaxAbsDifference(const GrayImage& a, const GrayImage& b);

}  // namespace gpu_pipeline

#endif  // SRC_CPU_REFERENCE_H_
