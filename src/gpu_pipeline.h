// Copyright 2026 Manojna Reddy Kamaram
//
// Runs a chain of grayscale operations on the GPU for one image at a time,
// reusing device buffers across images and timing every stage with CUDA
// events.

#ifndef SRC_GPU_PIPELINE_H_
#define SRC_GPU_PIPELINE_H_

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "src/filter_common.h"
#include "src/image_io.h"

namespace gpu_pipeline {

struct PipelineConfig {
  std::vector<Operation> operations;
  float sigma = 1.5f;
  int box_size = 5;
};

struct GpuResult {
  float upload_ms = 0.0f;
  float download_ms = 0.0f;
  // stage_ms[0] is the BGR-to-gray conversion; stage_ms[i] (i >= 1) is
  // operations[i - 1].
  std::vector<float> stage_ms;
  // Output of every stage (same indexing as stage_ms) when all stages were
  // requested; otherwise only the final image.
  std::vector<GrayImage> stage_outputs;
};

class GpuPipeline {
 public:
  explicit GpuPipeline(const PipelineConfig& config);
  ~GpuPipeline();

  GpuPipeline(const GpuPipeline&) = delete;
  GpuPipeline& operator=(const GpuPipeline&) = delete;

  // Uploads constant data (Gaussian weights) and creates CUDA events.
  // Must succeed before Process() is called.
  bool Initialize(std::string* error);

  // Processes one image. If `keep_all_stages` is true, every intermediate
  // image is copied back (outside the timed regions) for validation/saving.
  bool Process(const ColorImage& input, bool keep_all_stages,
               GpuResult* result, std::string* error);

 private:
  bool EnsureCapacity(size_t pixel_count, std::string* error);
  bool RunOperation(Operation op, const uint8_t* d_in, uint8_t* d_out,
                    int width, int height, std::string* error);
  bool ElapsedMs(float* ms, std::string* error);
  void FreeBuffers();

  PipelineConfig config_;
  int gaussian_radius_ = 0;
  size_t capacity_ = 0;
  uint8_t* d_bgr_ = nullptr;
  uint8_t* d_gray_[2] = {nullptr, nullptr};
  float* d_temp_ = nullptr;
  unsigned int* d_histogram_ = nullptr;
  uint8_t* d_lut_ = nullptr;
  cudaEvent_t start_ = nullptr;
  cudaEvent_t stop_ = nullptr;
};

// Prints the name and key properties of `device` and makes it current.
// Also forces CUDA context creation so it is not counted in timings.
bool SelectAndDescribeDevice(int device, std::string* description,
                             std::string* error);

}  // namespace gpu_pipeline

#endif  // SRC_GPU_PIPELINE_H_
