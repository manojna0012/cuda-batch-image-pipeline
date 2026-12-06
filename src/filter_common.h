// Copyright 2026 Manojna Reddy Kamaram
//
// Constants and helpers shared by the GPU kernels and the CPU reference
// implementation, so that both sides compute exactly the same math.

#ifndef SRC_FILTER_COMMON_H_
#define SRC_FILTER_COMMON_H_

#include <cmath>
#include <string>
#include <vector>

namespace gpu_pipeline {

// Largest Gaussian radius supported (the weights live in constant memory).
constexpr int kMaxGaussianRadius = 15;
// Largest NPP box-filter mask edge length accepted from the command line.
constexpr int kMaxBoxSize = 31;
// Number of intensity levels in an 8-bit image.
constexpr int kNumLevels = 256;

// The grayscale image operations that can be chained on the command line.
enum class Operation { kBlur, kBox, kSobel, kEqualize };

// Returns the command-line name of an operation ("blur", "box", ...).
std::string OperationName(Operation op);

// Parses an operation name. Returns false if the name is unknown.
bool ParseOperation(const std::string& name, Operation* op);

// Integer BT.601 luma conversion used by both CPU and GPU code.
// Inputs are 8-bit B, G, R values; the result is rounded to nearest.
inline int LumaFromBgr(int b, int g, int r) {
  return (114 * b + 587 * g + 299 * r + 500) / 1000;
}

// Builds a normalized 1-D Gaussian kernel of length 2 * radius + 1.
// The radius is ceil(3 * sigma), clamped to [1, kMaxGaussianRadius].
inline std::vector<float> MakeGaussianWeights(float sigma) {
  int radius = static_cast<int>(std::ceil(3.0f * sigma));
  if (radius < 1) radius = 1;
  if (radius > kMaxGaussianRadius) radius = kMaxGaussianRadius;
  std::vector<float> weights(2 * radius + 1);
  float sum = 0.0f;
  for (int i = -radius; i <= radius; ++i) {
    const float w = std::exp(-(i * i) / (2.0f * sigma * sigma));
    weights[i + radius] = w;
    sum += w;
  }
  for (float& w : weights) w /= sum;
  return weights;
}

// Clamps an index into [0, size - 1] (replicate-border addressing).
inline int ClampIndex(int i, int size) {
  return i < 0 ? 0 : (i >= size ? size - 1 : i);
}

}  // namespace gpu_pipeline

#endif  // SRC_FILTER_COMMON_H_
