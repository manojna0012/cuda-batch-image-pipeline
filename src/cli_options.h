// Copyright 2026 Manojna Reddy Kamaram
//
// Command-line option parsing for the gpu_pipeline executable.

#ifndef SRC_CLI_OPTIONS_H_
#define SRC_CLI_OPTIONS_H_

#include <string>
#include <vector>

#include "src/filter_common.h"

namespace gpu_pipeline {

struct Options {
  std::string input_dir = "data";
  std::string output_dir = "output";
  std::vector<Operation> operations = {Operation::kBlur, Operation::kSobel};
  float sigma = 1.5f;
  int box_size = 5;
  bool compare_cpu = true;
  bool cpu_only = false;
  bool save_steps = false;
  int synthetic_count = 0;
  int synthetic_size = 2048;
  int max_images = 0;   // 0 means no limit.
  int max_saved = -1;   // -1 means save outputs for every image.
  int device = 0;
  bool show_help = false;
};

// Parses argv into `options`. Accepts both "--name value" and
// "--name=value". Returns false and fills `error` on invalid input.
bool ParseOptions(int argc, char** argv, Options* options, std::string* error);

// Returns the --help text.
std::string UsageText(const std::string& program);

// Returns the operation chain as a comma-separated string.
std::string OperationsToString(const std::vector<Operation>& operations);

}  // namespace gpu_pipeline

#endif  // SRC_CLI_OPTIONS_H_
