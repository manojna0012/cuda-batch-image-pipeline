// Copyright 2026 Manojna Reddy Kamaram

#include "src/image_io.h"

#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

namespace gpu_pipeline {
namespace {

bool HasImageExtension(const std::string& path) {
  const size_t dot = path.find_last_of('.');
  const size_t slash = path.find_last_of('/');
  if (dot == std::string::npos ||
      (slash != std::string::npos && dot < slash)) {
    return false;
  }
  std::string ext = path.substr(dot);
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".tif" ||
         ext == ".tiff" || ext == ".bmp" || ext == ".pgm" || ext == ".ppm";
}

bool IsDirectory(const std::string& path) {
  struct stat info;
  return stat(path.c_str(), &info) == 0 && S_ISDIR(info.st_mode);
}

bool IsRegularFile(const std::string& path) {
  struct stat info;
  return stat(path.c_str(), &info) == 0 && S_ISREG(info.st_mode);
}

void CollectImages(const std::string& directory,
                   std::vector<std::string>* files) {
  DIR* dir = opendir(directory.c_str());
  if (dir == nullptr) return;
  while (const dirent* entry = readdir(dir)) {
    const std::string name = entry->d_name;
    if (name.empty() || name[0] == '.') continue;  // Skip hidden and . / ..
    const std::string path = directory + "/" + name;
    if (IsDirectory(path)) {
      CollectImages(path, files);
    } else if (IsRegularFile(path) && HasImageExtension(path)) {
      files->push_back(path);
    }
  }
  closedir(dir);
}

uint8_t ClampToByte(float value) {
  if (value < 0.0f) return 0;
  if (value > 255.0f) return 255;
  return static_cast<uint8_t>(value);
}

}  // namespace

std::vector<std::string> ListImageFiles(const std::string& directory) {
  std::vector<std::string> files;
  std::string root = directory;
  while (root.size() > 1 && root.back() == '/') root.pop_back();
  CollectImages(root, &files);
  std::sort(files.begin(), files.end());
  return files;
}

bool LoadColorImage(const std::string& path, ColorImage* image) {
  const cv::Mat mat = cv::imread(path, cv::IMREAD_COLOR);
  if (mat.empty() || mat.type() != CV_8UC3) return false;
  image->width = mat.cols;
  image->height = mat.rows;
  image->bgr.resize(static_cast<size_t>(mat.cols) * mat.rows * 3);
  const size_t row_bytes = static_cast<size_t>(mat.cols) * 3;
  for (int y = 0; y < mat.rows; ++y) {
    std::memcpy(image->bgr.data() + y * row_bytes, mat.ptr<uint8_t>(y),
                row_bytes);
  }
  return true;
}

bool SaveColorImage(const std::string& path, const ColorImage& image) {
  const cv::Mat mat(image.height, image.width, CV_8UC3,
                    const_cast<uint8_t*>(image.bgr.data()));
  try {
    return cv::imwrite(path, mat);
  } catch (const cv::Exception&) {
    return false;
  }
}

bool SaveGrayImage(const std::string& path, const GrayImage& image) {
  const cv::Mat mat(image.height, image.width, CV_8UC1,
                    const_cast<uint8_t*>(image.pixels.data()));
  try {
    return cv::imwrite(path, mat);
  } catch (const cv::Exception&) {
    return false;
  }
}

ColorImage MakeSyntheticImage(int width, int height, int seed) {
  ColorImage image;
  image.width = width;
  image.height = height;
  image.bgr.resize(static_cast<size_t>(width) * height * 3);
  std::mt19937 rng(seed);
  std::normal_distribution<float> noise(0.0f, 12.0f);
  std::uniform_real_distribution<float> unit(0.0f, 1.0f);
  // A few random ring centers give the edge detector something to find.
  const float cx = unit(rng) * width;
  const float cy = unit(rng) * height;
  const float ring_period = 40.0f + 80.0f * unit(rng);
  const float diag = std::sqrt(static_cast<float>(width) * width +
                               static_cast<float>(height) * height);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const float dx = x - cx;
      const float dy = y - cy;
      const float dist = std::sqrt(dx * dx + dy * dy);
      const float ring = (std::fmod(dist, ring_period) < ring_period / 2)
                             ? 60.0f : -60.0f;
      // Low-contrast gradient so histogram equalization has visible effect.
      const float base = 70.0f + 60.0f * (x + y) / diag;
      const size_t i = (static_cast<size_t>(y) * width + x) * 3;
      image.bgr[i + 0] = ClampToByte(base + ring * 0.6f + noise(rng));
      image.bgr[i + 1] = ClampToByte(base + ring * 0.8f + noise(rng));
      image.bgr[i + 2] = ClampToByte(base + ring + noise(rng));
    }
  }
  return image;
}

std::string FileStem(const std::string& path) {
  const size_t slash = path.find_last_of('/');
  std::string name =
      slash == std::string::npos ? path : path.substr(slash + 1);
  const size_t dot = name.find_last_of('.');
  if (dot != std::string::npos && dot > 0) name = name.substr(0, dot);
  return name;
}

bool EnsureDirectory(const std::string& directory) {
  // Create each path component in turn (like `mkdir -p`).
  for (size_t pos = 1; pos <= directory.size(); ++pos) {
    if (pos == directory.size() || directory[pos] == '/') {
      const std::string partial = directory.substr(0, pos);
      if (mkdir(partial.c_str(), 0755) != 0 && errno != EEXIST) {
        return false;
      }
    }
  }
  return IsDirectory(directory);
}

}  // namespace gpu_pipeline
