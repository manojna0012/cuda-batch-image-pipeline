// Copyright 2026 Manojna Reddy Kamaram

#include "src/cli_options.h"

#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

namespace gpu_pipeline {
namespace {

bool ParseInt(const std::string& text, int* value) {
  char* end = nullptr;
  const long parsed = std::strtol(text.c_str(), &end, 10);  // NOLINT
  if (text.empty() || *end != '\0') return false;
  *value = static_cast<int>(parsed);
  return true;
}

bool ParseFloat(const std::string& text, float* value) {
  char* end = nullptr;
  const float parsed = std::strtof(text.c_str(), &end);
  if (text.empty() || *end != '\0') return false;
  *value = parsed;
  return true;
}

bool ParseOperationList(const std::string& text,
                        std::vector<Operation>* operations,
                        std::string* error) {
  operations->clear();
  std::stringstream stream(text);
  std::string name;
  while (std::getline(stream, name, ',')) {
    if (name.empty()) continue;
    Operation op;
    if (!ParseOperation(name, &op)) {
      *error = "unknown operation '" + name +
               "' (expected blur, box, sobel or equalize)";
      return false;
    }
    operations->push_back(op);
  }
  return true;
}

bool IsFlag(const std::string& name) {
  return name == "--help" || name == "-h" || name == "--compare-cpu" ||
         name == "--no-compare-cpu" || name == "--cpu-only" ||
         name == "--save-steps";
}

}  // namespace

bool ParseOptions(int argc, char** argv, Options* options,
                  std::string* error) {
  for (int i = 1; i < argc; ++i) {
    std::string name = argv[i];
    std::string value;
    const size_t equals = name.find('=');
    if (equals != std::string::npos) {
      value = name.substr(equals + 1);
      name = name.substr(0, equals);
    } else if (!IsFlag(name)) {
      if (i + 1 >= argc) {
        *error = "missing value for " + name;
        return false;
      }
      value = argv[++i];
    }

    bool ok = true;
    if (name == "--help" || name == "-h") {
      options->show_help = true;
    } else if (name == "--compare-cpu") {
      options->compare_cpu = true;
    } else if (name == "--no-compare-cpu") {
      options->compare_cpu = false;
    } else if (name == "--cpu-only") {
      options->cpu_only = true;
    } else if (name == "--save-steps") {
      options->save_steps = true;
    } else if (name == "--input") {
      options->input_dir = value;
    } else if (name == "--output") {
      options->output_dir = value;
    } else if (name == "--ops") {
      if (!ParseOperationList(value, &options->operations, error)) {
        return false;
      }
    } else if (name == "--sigma") {
      ok = ParseFloat(value, &options->sigma) && options->sigma > 0.0f;
    } else if (name == "--box-size") {
      ok = ParseInt(value, &options->box_size) && options->box_size >= 1 &&
           options->box_size <= kMaxBoxSize && options->box_size % 2 == 1;
    } else if (name == "--synthetic") {
      ok = ParseInt(value, &options->synthetic_count) &&
           options->synthetic_count >= 0;
    } else if (name == "--synthetic-size") {
      ok = ParseInt(value, &options->synthetic_size) &&
           options->synthetic_size >= 16 && options->synthetic_size <= 16384;
    } else if (name == "--max-images") {
      ok = ParseInt(value, &options->max_images) && options->max_images >= 0;
    } else if (name == "--max-saved") {
      ok = ParseInt(value, &options->max_saved) && options->max_saved >= -1;
    } else if (name == "--device") {
      ok = ParseInt(value, &options->device) && options->device >= 0;
    } else {
      *error = "unknown option " + name;
      return false;
    }
    if (!ok) {
      *error = "invalid value '" + value + "' for " + name;
      return false;
    }
  }
  if (options->sigma > kMaxGaussianRadius / 3.0f) {
    std::ostringstream message;
    message << "--sigma must be <= " << kMaxGaussianRadius / 3.0f;
    *error = message.str();
    return false;
  }
  return true;
}

std::string UsageText(const std::string& program) {
  std::ostringstream text;
  text << "Usage: " << program << " [options]\n"
       << "\n"
       << "Batch image processing on the GPU. Every image is converted to\n"
       << "grayscale and then passed through a chain of operations.\n"
       << "\n"
       << "Options:\n"
       << "  --input DIR          Folder searched recursively for images\n"
       << "                       (png/jpg/tif/bmp/pgm/ppm). Use 'none' to\n"
       << "                       skip files (synthetic only). Default: data\n"
       << "  --output DIR         Folder for results. Default: output\n"
       << "  --ops LIST           Comma-separated chain of: blur, box, sobel,\n"
       << "                       equalize. Default: blur,sobel\n"
       << "                         blur     = Gaussian blur (custom kernel)\n"
       << "                         box      = box filter (NPP library)\n"
       << "                         sobel    = Sobel edge magnitude\n"
       << "                         equalize = histogram equalization\n"
       << "  --sigma F            Gaussian sigma, 0 < F <= 5. Default: 1.5\n"
       << "  --box-size N         Odd NPP box size 1..31. Default: 5\n"
       << "  --synthetic N        Also generate N synthetic images\n"
       << "  --synthetic-size N   Synthetic image edge length. Default: 2048\n"
       << "  --max-images N       Process at most N files (0 = all)\n"
       << "  --max-saved N        Save images for only the first N inputs\n"
       << "                       (-1 = all). CSV/log cover every image.\n"
       << "  --save-steps         Also save every intermediate stage\n"
       << "  --compare-cpu        Validate against the CPU (default)\n"
       << "  --no-compare-cpu     Skip CPU validation and speedup numbers\n"
       << "  --cpu-only           Run only the CPU implementation\n"
       << "  --device N           CUDA device index. Default: 0\n"
       << "  -h, --help           Show this help\n";
  return text.str();
}

std::string OperationsToString(const std::vector<Operation>& operations) {
  std::string text;
  for (size_t i = 0; i < operations.size(); ++i) {
    if (i > 0) text += ",";
    text += OperationName(operations[i]);
  }
  return text.empty() ? "(none)" : text;
}

}  // namespace gpu_pipeline
