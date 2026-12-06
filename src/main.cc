// Copyright 2026 Manojna Reddy Kamaram
//
// gpu_pipeline: batch GPU image processing with per-stage timing, CPU
// validation and before/after outputs. Run with --help for options.

#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "src/cli_options.h"
#include "src/cpu_reference.h"
#include "src/filter_common.h"
#include "src/gpu_pipeline.h"
#include "src/image_io.h"

namespace gpu_pipeline {
namespace {

// Largest per-pixel difference accepted between GPU and CPU outputs.
// Float rounding (e.g. fused multiply-add on the GPU) may move a value by 1.
constexpr int kTolerance = 1;
// Number of timing columns: gray + one per Operation value.
constexpr int kNumStageColumns = 5;

struct InputItem {
  std::string name;  // Unique, file-system-safe name used for outputs.
  std::string path;  // Empty for synthetic images.
  int seed = 0;
};

struct ImageReport {
  std::string name;
  int width = 0;
  int height = 0;
  float upload_ms = 0.0f;
  float download_ms = 0.0f;
  // Index 0 is gray; index 1 + static_cast<int>(op) is each operation.
  std::array<float, kNumStageColumns> stage_ms = {};
  double cpu_ms = 0.0;
  int max_diff = 0;
  bool passed = true;

  float GpuKernelMs() const {
    float total = 0.0f;
    for (float ms : stage_ms) total += ms;
    return total;
  }
  float GpuTotalMs() const { return upload_ms + GpuKernelMs() + download_ms; }
};

int StageColumn(Operation op) { return 1 + static_cast<int>(op); }

double MillisecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

std::vector<InputItem> GatherInputs(const Options& options) {
  std::vector<InputItem> items;
  std::vector<std::string> files;
  if (options.input_dir != "none") files = ListImageFiles(options.input_dir);
  if (options.max_images > 0 &&
      static_cast<int>(files.size()) > options.max_images) {
    files.resize(options.max_images);
  }
  for (const std::string& path : files) {
    InputItem item;
    item.path = path;
    items.push_back(item);
  }
  for (int i = 0; i < options.synthetic_count; ++i) {
    InputItem item;
    item.seed = 1000 + i;
    items.push_back(item);
  }
  for (size_t i = 0; i < items.size(); ++i) {
    std::ostringstream name;
    name << std::setw(3) << std::setfill('0') << i << "_"
         << (items[i].path.empty()
                 ? "synthetic" + std::to_string(items[i].seed)
                 : FileStem(items[i].path));
    items[i].name = name.str();
  }
  return items;
}

std::string OpsForFileName(const std::vector<Operation>& operations) {
  std::string text = "gray";
  for (Operation op : operations) text += "-" + OperationName(op);
  return text;
}

// Saves before/after (and optionally every step) images for one input.
void SaveOutputs(const Options& options, const InputItem& item,
                 const ColorImage& input,
                 const std::vector<GrayImage>& stages) {
  const std::string prefix = options.output_dir + "/" + item.name;
  if (!SaveColorImage(prefix + "_before.png", input)) {
    std::printf("  warning: could not write %s_before.png\n", prefix.c_str());
  }
  if (!SaveGrayImage(
          prefix + "_after_" + OpsForFileName(options.operations) + ".png",
          stages.back())) {
    std::printf("  warning: could not write after image for %s\n",
                item.name.c_str());
  }
  if (options.save_steps && stages.size() > 1) {
    for (size_t i = 0; i < stages.size(); ++i) {
      const std::string stage_name =
          i == 0 ? "gray" : OperationName(options.operations[i - 1]);
      SaveGrayImage(prefix + "_step" + std::to_string(i) + "_" + stage_name +
                        ".png",
                    stages[i]);
    }
  }
}

// Runs the whole chain on the CPU (used for --cpu-only).
std::vector<GrayImage> RunCpuChain(const Options& options,
                                   const ColorImage& input,
                                   ImageReport* report) {
  std::vector<GrayImage> stages(1);
  auto start = std::chrono::steady_clock::now();
  CpuBgrToGray(input, &stages[0]);
  for (Operation op : options.operations) {
    GrayImage next;
    CpuApply(op, stages.back(), options.sigma, options.box_size, &next);
    stages.push_back(next);
  }
  report->cpu_ms = MillisecondsSince(start);
  return stages;
}

// Validates each GPU stage against the CPU applied to the GPU's previous
// stage, so a mismatch is attributed to exactly one kernel.
void ValidateAgainstCpu(const Options& options, const ColorImage& input,
                        const std::vector<GrayImage>& gpu_stages,
                        ImageReport* report) {
  GrayImage expected;
  auto start = std::chrono::steady_clock::now();
  CpuBgrToGray(input, &expected);
  double cpu_ms = MillisecondsSince(start);
  int max_diff = MaxAbsDifference(expected, gpu_stages[0]);
  for (size_t i = 0; i < options.operations.size(); ++i) {
    start = std::chrono::steady_clock::now();
    CpuApply(options.operations[i], gpu_stages[i], options.sigma,
             options.box_size, &expected);
    cpu_ms += MillisecondsSince(start);
    const int diff = MaxAbsDifference(expected, gpu_stages[i + 1]);
    if (diff > kTolerance) {
      std::printf("  stage %s differs from CPU by up to %d\n",
                  OperationName(options.operations[i]).c_str(), diff);
    }
    if (diff > max_diff) max_diff = diff;
  }
  report->cpu_ms = cpu_ms;
  report->max_diff = max_diff;
  report->passed = max_diff <= kTolerance;
}

void WriteCsvHeader(std::ofstream* csv) {
  *csv << "image,width,height,megapixels,upload_ms,gray_ms,blur_ms,box_ms,"
          "sobel_ms,equalize_ms,download_ms,gpu_kernel_ms,gpu_total_ms,"
          "cpu_ms,speedup_vs_cpu,max_abs_diff,status\n";
}

void WriteCsvRow(const ImageReport& r, bool have_gpu, bool have_cpu,
                 std::ofstream* csv) {
  const double megapixels = static_cast<double>(r.width) * r.height / 1e6;
  *csv << r.name << "," << r.width << "," << r.height << "," << std::fixed
       << std::setprecision(3) << megapixels << "," << r.upload_ms;
  for (float ms : r.stage_ms) *csv << "," << ms;
  *csv << "," << r.download_ms << "," << r.GpuKernelMs() << ","
       << r.GpuTotalMs() << "," << r.cpu_ms << ",";
  if (have_gpu && have_cpu && r.GpuTotalMs() > 0.0f) {
    *csv << r.cpu_ms / r.GpuTotalMs();
  }
  *csv << "," << r.max_diff << ","
       << (!have_cpu || !have_gpu ? "not_checked"
                                  : (r.passed ? "PASS" : "FAIL"))
       << "\n";
}

int Run(const Options& options) {
  const bool use_gpu = !options.cpu_only;
  const bool use_cpu = options.cpu_only || options.compare_cpu;

  std::vector<InputItem> items = GatherInputs(options);
  if (items.empty()) {
    std::fprintf(stderr,
                 "No images found in '%s'. Add images (see "
                 "data/download_data.sh) or use --synthetic N.\n",
                 options.input_dir.c_str());
    return 1;
  }
  if (!EnsureDirectory(options.output_dir)) {
    std::fprintf(stderr, "Cannot create output folder '%s'\n",
                 options.output_dir.c_str());
    return 1;
  }

  std::printf("=== GPU batch image pipeline ===\n");
  std::printf("Input folder : %s\n", options.input_dir.c_str());
  std::printf("Output folder: %s\n", options.output_dir.c_str());
  std::printf("Images       : %zu (%d synthetic of %dx%d)\n", items.size(),
              options.synthetic_count, options.synthetic_size,
              options.synthetic_size);
  std::printf("Operations   : gray,%s\n",
              OperationsToString(options.operations).c_str());
  std::printf("Sigma / box  : %.2f / %d\n", options.sigma, options.box_size);
  std::printf("Mode         : %s\n",
              options.cpu_only ? "CPU only"
                               : (options.compare_cpu ? "GPU + CPU check"
                                                      : "GPU only"));

  PipelineConfig config;
  config.operations = options.operations;
  config.sigma = options.sigma;
  config.box_size = options.box_size;
  GpuPipeline pipeline(config);
  std::string error;
  if (use_gpu) {
    std::string description;
    if (!SelectAndDescribeDevice(options.device, &description, &error) ||
        !pipeline.Initialize(&error)) {
      std::fprintf(stderr, "CUDA error: %s\n", error.c_str());
      return 1;
    }
    std::printf("%s\n", description.c_str());
    // Warm-up run so one-time module loading is not counted in timings.
    GpuResult warmup;
    if (!pipeline.Process(MakeSyntheticImage(64, 64, 1), false, &warmup,
                          &error)) {
      std::fprintf(stderr, "CUDA error during warm-up: %s\n", error.c_str());
      return 1;
    }
  }
  std::printf("\n");

  std::ofstream csv(options.output_dir + "/timings.csv");
  WriteCsvHeader(&csv);

  std::vector<ImageReport> reports;
  int failures = 0;
  int skipped = 0;
  for (size_t index = 0; index < items.size(); ++index) {
    const InputItem& item = items[index];
    ColorImage input;
    if (item.path.empty()) {
      input = MakeSyntheticImage(options.synthetic_size,
                                 options.synthetic_size, item.seed);
    } else if (!LoadColorImage(item.path, &input)) {
      std::printf("[%zu/%zu] %s: could not read, skipped\n", index + 1,
                  items.size(), item.path.c_str());
      ++skipped;
      continue;
    }

    ImageReport report;
    report.name = item.name;
    report.width = input.width;
    report.height = input.height;
    const bool save_images = options.max_saved < 0 ||
                             static_cast<int>(index) < options.max_saved;
    std::vector<GrayImage> stages;

    if (use_gpu) {
      const bool keep_all = options.compare_cpu || options.save_steps;
      GpuResult result;
      if (!pipeline.Process(input, keep_all, &result, &error)) {
        std::fprintf(stderr, "CUDA error on %s: %s\n", item.name.c_str(),
                     error.c_str());
        return 1;
      }
      report.upload_ms = result.upload_ms;
      report.download_ms = result.download_ms;
      report.stage_ms[0] = result.stage_ms[0];
      for (size_t i = 0; i < options.operations.size(); ++i) {
        report.stage_ms[StageColumn(options.operations[i])] +=
            result.stage_ms[i + 1];
      }
      stages = result.stage_outputs;
      if (options.compare_cpu) {
        ValidateAgainstCpu(options, input, stages, &report);
        if (!report.passed) ++failures;
      }
    } else {
      stages = RunCpuChain(options, input, &report);
    }

    if (save_images) SaveOutputs(options, item, input, stages);
    WriteCsvRow(report, use_gpu, use_cpu, &csv);

    std::printf("[%zu/%zu] %-28s %5dx%-5d", index + 1, items.size(),
                item.name.c_str(), input.width, input.height);
    if (use_gpu) {
      std::printf("  GPU %8.3f ms (kernels %7.3f)", report.GpuTotalMs(),
                  report.GpuKernelMs());
    }
    if (use_cpu) std::printf("  CPU %9.2f ms", report.cpu_ms);
    if (use_gpu && options.compare_cpu) {
      std::printf("  x%6.1f  diff %d %s",
                  report.cpu_ms / report.GpuTotalMs(), report.max_diff,
                  report.passed ? "PASS" : "FAIL");
    }
    std::printf("\n");
    reports.push_back(report);
  }

  // Summary.
  double megapixels = 0.0, gpu_kernel_ms = 0.0, gpu_total_ms = 0.0,
         cpu_ms = 0.0;
  for (const ImageReport& r : reports) {
    megapixels += static_cast<double>(r.width) * r.height / 1e6;
    gpu_kernel_ms += r.GpuKernelMs();
    gpu_total_ms += r.GpuTotalMs();
    cpu_ms += r.cpu_ms;
  }
  std::ostringstream summary;
  summary << std::fixed << std::setprecision(2);
  summary << "=== Summary ===\n"
          << "Images processed      : " << reports.size() << " (" << skipped
          << " skipped)\n"
          << "Total megapixels      : " << megapixels << "\n"
          << "Operations            : gray,"
          << OperationsToString(options.operations) << "\n";
  if (use_gpu) {
    summary << "GPU kernel time       : " << gpu_kernel_ms << " ms\n"
            << "GPU time incl. copies : " << gpu_total_ms << " ms\n";
    if (gpu_kernel_ms > 0) {
      summary << "GPU kernel throughput : "
              << megapixels / (gpu_kernel_ms / 1000.0) << " MP/s\n";
    }
  }
  if (use_cpu) {
    summary << "CPU reference time    : " << cpu_ms << " ms\n";
    if (cpu_ms > 0) {
      summary << "CPU throughput        : " << megapixels / (cpu_ms / 1000.0)
              << " MP/s\n";
    }
  }
  if (use_gpu && options.compare_cpu && gpu_total_ms > 0) {
    summary << "Speedup (incl. copies): " << cpu_ms / gpu_total_ms << "x\n"
            << "Speedup (kernels only): " << cpu_ms / gpu_kernel_ms << "x\n"
            << "Validation            : "
            << (failures == 0 ? "all images PASS" : "FAILURES: ")
            << (failures == 0 ? "" : std::to_string(failures)) << " (tolerance "
            << kTolerance << ")\n";
  }
  summary << "Per-image CSV         : " << options.output_dir
          << "/timings.csv\n";
  std::printf("\n%s", summary.str().c_str());
  std::ofstream(options.output_dir + "/summary.txt") << summary.str();
  return failures == 0 ? 0 : 2;
}

}  // namespace
}  // namespace gpu_pipeline

int main(int argc, char** argv) {
  // Line-buffer stdout so log lines and errors stay in order when piped.
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  gpu_pipeline::Options options;
  std::string error;
  if (!gpu_pipeline::ParseOptions(argc, argv, &options, &error)) {
    std::fprintf(stderr, "Error: %s\n\n%s", error.c_str(),
                 gpu_pipeline::UsageText(argv[0]).c_str());
    return 1;
  }
  if (options.show_help) {
    std::printf("%s", gpu_pipeline::UsageText(argv[0]).c_str());
    return 0;
  }
  return gpu_pipeline::Run(options);
}
