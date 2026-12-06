// Copyright 2026 Manojna Reddy Kamaram

#include "src/filter_common.h"

#include <string>

namespace gpu_pipeline {

std::string OperationName(Operation op) {
  switch (op) {
    case Operation::kBlur:
      return "blur";
    case Operation::kBox:
      return "box";
    case Operation::kSobel:
      return "sobel";
    case Operation::kEqualize:
      return "equalize";
  }
  return "unknown";
}

bool ParseOperation(const std::string& name, Operation* op) {
  if (name == "blur") {
    *op = Operation::kBlur;
  } else if (name == "box") {
    *op = Operation::kBox;
  } else if (name == "sobel") {
    *op = Operation::kSobel;
  } else if (name == "equalize") {
    *op = Operation::kEqualize;
  } else {
    return false;
  }
  return true;
}

}  // namespace gpu_pipeline
