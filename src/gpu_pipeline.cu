// Copyright 2026 Manojna Reddy Kamaram

#include "src/gpu_pipeline.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include "src/gpu_kernels.h"

namespace gpu_pipeline {
namespace {

// Converts a CUDA status into an error message. Returns true on success.
bool CheckCuda(cudaError_t status, const char* what, std::string* error) {
  if (status == cudaSuccess) return true;
  *error = std::string(what) + ": " + cudaGetErrorString(status);
  return false;
}

}  // namespace

GpuPipeline::GpuPipeline(const PipelineConfig& config) : config_(config) {}

GpuPipeline::~GpuPipeline() {
  FreeBuffers();
  if (start_ != nullptr) cudaEventDestroy(start_);
  if (stop_ != nullptr) cudaEventDestroy(stop_);
}

bool GpuPipeline::Initialize(std::string* error) {
  const std::vector<float> weights = MakeGaussianWeights(config_.sigma);
  gaussian_radius_ = static_cast<int>(weights.size() / 2);
  if (!UploadGaussianWeights(weights)) {
    *error = "failed to upload Gaussian weights to constant memory";
    return false;
  }
  return CheckCuda(cudaEventCreate(&start_), "cudaEventCreate", error) &&
         CheckCuda(cudaEventCreate(&stop_), "cudaEventCreate", error);
}

void GpuPipeline::FreeBuffers() {
  cudaFree(d_bgr_);
  cudaFree(d_gray_[0]);
  cudaFree(d_gray_[1]);
  cudaFree(d_temp_);
  cudaFree(d_histogram_);
  cudaFree(d_lut_);
  d_bgr_ = nullptr;
  d_gray_[0] = d_gray_[1] = nullptr;
  d_temp_ = nullptr;
  d_histogram_ = nullptr;
  d_lut_ = nullptr;
  capacity_ = 0;
}

bool GpuPipeline::EnsureCapacity(size_t pixel_count, std::string* error) {
  if (pixel_count <= capacity_) return true;
  FreeBuffers();
  if (!CheckCuda(cudaMalloc(&d_bgr_, pixel_count * 3), "cudaMalloc bgr",
                 error) ||
      !CheckCuda(cudaMalloc(&d_gray_[0], pixel_count), "cudaMalloc gray",
                 error) ||
      !CheckCuda(cudaMalloc(&d_gray_[1], pixel_count), "cudaMalloc gray",
                 error) ||
      !CheckCuda(cudaMalloc(&d_temp_, pixel_count * sizeof(float)),
                 "cudaMalloc temp", error) ||
      !CheckCuda(cudaMalloc(&d_histogram_, kNumLevels * sizeof(unsigned int)),
                 "cudaMalloc histogram", error) ||
      !CheckCuda(cudaMalloc(&d_lut_, kNumLevels), "cudaMalloc lut", error)) {
    FreeBuffers();
    return false;
  }
  capacity_ = pixel_count;
  return true;
}

bool GpuPipeline::ElapsedMs(float* ms, std::string* error) {
  return CheckCuda(cudaEventRecord(stop_), "cudaEventRecord", error) &&
         CheckCuda(cudaEventSynchronize(stop_), "cudaEventSynchronize",
                   error) &&
         CheckCuda(cudaEventElapsedTime(ms, start_, stop_),
                   "cudaEventElapsedTime", error);
}

bool GpuPipeline::RunOperation(Operation op, const uint8_t* d_in,
                               uint8_t* d_out, int width, int height,
                               std::string* error) {
  switch (op) {
    case Operation::kBlur:
      LaunchGaussianBlur(d_in, d_temp_, d_out, width, height,
                         gaussian_radius_);
      break;
    case Operation::kBox:
      if (!LaunchNppBoxFilter(d_in, d_out, width, height, config_.box_size)) {
        *error = "nppiFilterBoxBorder_8u_C1R failed";
        return false;
      }
      break;
    case Operation::kSobel:
      LaunchSobel(d_in, d_out, width, height);
      break;
    case Operation::kEqualize:
      LaunchEqualize(d_in, d_out, d_histogram_, d_lut_, width, height);
      break;
  }
  return CheckCuda(cudaGetLastError(), OperationName(op).c_str(), error);
}

bool GpuPipeline::Process(const ColorImage& input, bool keep_all_stages,
                          GpuResult* result, std::string* error) {
  const int width = input.width;
  const int height = input.height;
  const size_t pixel_count = static_cast<size_t>(width) * height;
  if (!EnsureCapacity(pixel_count, error)) return false;

  *result = GpuResult();
  GrayImage scratch;
  scratch.width = width;
  scratch.height = height;
  auto download = [&](const uint8_t* d_src) -> bool {
    scratch.pixels.resize(pixel_count);
    if (!CheckCuda(cudaMemcpy(scratch.pixels.data(), d_src, pixel_count,
                              cudaMemcpyDeviceToHost),
                   "cudaMemcpy D2H", error)) {
      return false;
    }
    result->stage_outputs.push_back(scratch);
    return true;
  };

  // Upload.
  float ms = 0.0f;
  cudaEventRecord(start_);
  if (!CheckCuda(cudaMemcpy(d_bgr_, input.bgr.data(), pixel_count * 3,
                            cudaMemcpyHostToDevice),
                 "cudaMemcpy H2D", error) ||
      !ElapsedMs(&result->upload_ms, error)) {
    return false;
  }

  // Stage 0: color to gray.
  cudaEventRecord(start_);
  LaunchBgrToGray(d_bgr_, d_gray_[0], width, height);
  if (!CheckCuda(cudaGetLastError(), "gray", error) ||
      !ElapsedMs(&ms, error)) {
    return false;
  }
  result->stage_ms.push_back(ms);
  if (keep_all_stages && !download(d_gray_[0])) return false;

  // Operations ping-pong between the two gray buffers.
  int current = 0;
  for (Operation op : config_.operations) {
    cudaEventRecord(start_);
    if (!RunOperation(op, d_gray_[current], d_gray_[1 - current], width,
                      height, error) ||
        !ElapsedMs(&ms, error)) {
      return false;
    }
    result->stage_ms.push_back(ms);
    current = 1 - current;
    if (keep_all_stages && !download(d_gray_[current])) return false;
  }

  // Final download (timed). When all stages were kept, the final image is
  // already in stage_outputs; we still time a download for fair reporting.
  scratch.pixels.resize(pixel_count);
  cudaEventRecord(start_);
  if (!CheckCuda(cudaMemcpy(scratch.pixels.data(), d_gray_[current],
                            pixel_count, cudaMemcpyDeviceToHost),
                 "cudaMemcpy D2H", error) ||
      !ElapsedMs(&result->download_ms, error)) {
    return false;
  }
  if (!keep_all_stages) result->stage_outputs.push_back(scratch);
  return true;
}

bool SelectAndDescribeDevice(int device, std::string* description,
                             std::string* error) {
  int count = 0;
  if (!CheckCuda(cudaGetDeviceCount(&count), "cudaGetDeviceCount", error)) {
    return false;
  }
  if (device < 0 || device >= count) {
    std::ostringstream message;
    message << "device " << device << " requested but " << count
            << " CUDA device(s) found";
    *error = message.str();
    return false;
  }
  cudaDeviceProp props;
  if (!CheckCuda(cudaSetDevice(device), "cudaSetDevice", error) ||
      !CheckCuda(cudaGetDeviceProperties(&props, device),
                 "cudaGetDeviceProperties", error) ||
      !CheckCuda(cudaFree(nullptr), "context creation", error)) {
    return false;
  }
  std::ostringstream text;
  text << "GPU " << device << ": " << props.name << " (compute capability "
       << props.major << "." << props.minor << ", "
       << props.multiProcessorCount << " SMs, "
       << props.totalGlobalMem / (1024 * 1024) << " MiB)";
  *description = text.str();
  return true;
}

}  // namespace gpu_pipeline
