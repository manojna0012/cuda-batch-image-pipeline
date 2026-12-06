// Copyright 2026 Manojna Reddy Kamaram

#include "src/cpu_reference.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace gpu_pipeline {
namespace {

void ResizeLike(const GrayImage& input, GrayImage* output) {
  output->width = input.width;
  output->height = input.height;
  output->pixels.resize(input.pixels.size());
}

}  // namespace

void CpuBgrToGray(const ColorImage& input, GrayImage* output) {
  output->width = input.width;
  output->height = input.height;
  const size_t count = static_cast<size_t>(input.width) * input.height;
  output->pixels.resize(count);
  for (size_t i = 0; i < count; ++i) {
    output->pixels[i] = static_cast<uint8_t>(LumaFromBgr(
        input.bgr[3 * i], input.bgr[3 * i + 1], input.bgr[3 * i + 2]));
  }
}

void CpuGaussianBlur(const GrayImage& input, float sigma, GrayImage* output) {
  const std::vector<float> weights = MakeGaussianWeights(sigma);
  const int radius = static_cast<int>(weights.size() / 2);
  const int w = input.width;
  const int h = input.height;
  std::vector<float> temp(static_cast<size_t>(w) * h);
  // Horizontal pass into a float buffer (same order of summation as GPU).
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      float sum = 0.0f;
      for (int k = -radius; k <= radius; ++k) {
        sum += weights[k + radius] *
               input.pixels[static_cast<size_t>(y) * w + ClampIndex(x + k, w)];
      }
      temp[static_cast<size_t>(y) * w + x] = sum;
    }
  }
  // Vertical pass, rounding back to 8 bits.
  ResizeLike(input, output);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      float sum = 0.0f;
      for (int k = -radius; k <= radius; ++k) {
        sum += weights[k + radius] *
               temp[static_cast<size_t>(ClampIndex(y + k, h)) * w + x];
      }
      const int value = static_cast<int>(sum + 0.5f);
      output->pixels[static_cast<size_t>(y) * w + x] =
          static_cast<uint8_t>(std::min(255, std::max(0, value)));
    }
  }
}

void CpuBoxFilter(const GrayImage& input, int box_size, GrayImage* output) {
  const int radius = box_size / 2;
  const int w = input.width;
  const int h = input.height;
  const int area = box_size * box_size;
  ResizeLike(input, output);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      int sum = 0;
      for (int dy = -radius; dy <= radius; ++dy) {
        const size_t row = static_cast<size_t>(ClampIndex(y + dy, h)) * w;
        for (int dx = -radius; dx <= radius; ++dx) {
          sum += input.pixels[row + ClampIndex(x + dx, w)];
        }
      }
      output->pixels[static_cast<size_t>(y) * w + x] =
          static_cast<uint8_t>((sum + area / 2) / area);
    }
  }
}

void CpuSobel(const GrayImage& input, GrayImage* output) {
  const int w = input.width;
  const int h = input.height;
  ResizeLike(input, output);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      int p[3][3];
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          p[dy + 1][dx + 1] =
              input.pixels[static_cast<size_t>(ClampIndex(y + dy, h)) * w +
                           ClampIndex(x + dx, w)];
        }
      }
      const int gx = (p[0][2] + 2 * p[1][2] + p[2][2]) -
                     (p[0][0] + 2 * p[1][0] + p[2][0]);
      const int gy = (p[2][0] + 2 * p[2][1] + p[2][2]) -
                     (p[0][0] + 2 * p[0][1] + p[0][2]);
      const float magnitude =
          std::sqrt(static_cast<float>(gx * gx + gy * gy));
      const int value = static_cast<int>(magnitude + 0.5f);
      output->pixels[static_cast<size_t>(y) * w + x] =
          static_cast<uint8_t>(std::min(255, value));
    }
  }
}

void CpuEqualize(const GrayImage& input, GrayImage* output) {
  unsigned int histogram[kNumLevels] = {0};
  for (uint8_t v : input.pixels) ++histogram[v];
  unsigned int cdf[kNumLevels];
  unsigned int running = 0;
  for (int i = 0; i < kNumLevels; ++i) {
    running += histogram[i];
    cdf[i] = running;
  }
  unsigned int cdf_min = 0;
  for (int i = 0; i < kNumLevels; ++i) {
    if (cdf[i] > 0) {
      cdf_min = cdf[i];
      break;
    }
  }
  const unsigned int total = running;
  uint8_t lut[kNumLevels];
  for (int i = 0; i < kNumLevels; ++i) {
    if (total == cdf_min) {
      lut[i] = static_cast<uint8_t>(i);  // Constant image: leave unchanged.
    } else if (cdf[i] < cdf_min) {
      lut[i] = 0;
    } else {
      const uint64_t denominator = total - cdf_min;
      const uint64_t numerator =
          static_cast<uint64_t>(cdf[i] - cdf_min) * 255 + denominator / 2;
      lut[i] = static_cast<uint8_t>(numerator / denominator);
    }
  }
  ResizeLike(input, output);
  for (size_t i = 0; i < input.pixels.size(); ++i) {
    output->pixels[i] = lut[input.pixels[i]];
  }
}

void CpuApply(Operation op, const GrayImage& input, float sigma, int box_size,
              GrayImage* output) {
  switch (op) {
    case Operation::kBlur:
      CpuGaussianBlur(input, sigma, output);
      break;
    case Operation::kBox:
      CpuBoxFilter(input, box_size, output);
      break;
    case Operation::kSobel:
      CpuSobel(input, output);
      break;
    case Operation::kEqualize:
      CpuEqualize(input, output);
      break;
  }
}

int MaxAbsDifference(const GrayImage& a, const GrayImage& b) {
  if (a.width != b.width || a.height != b.height ||
      a.pixels.size() != b.pixels.size()) {
    return 255;
  }
  int max_diff = 0;
  for (size_t i = 0; i < a.pixels.size(); ++i) {
    max_diff = std::max(max_diff, std::abs(a.pixels[i] - b.pixels[i]));
  }
  return max_diff;
}

}  // namespace gpu_pipeline
