// Copyright 2026 Manojna Reddy Kamaram
//
// Image containers plus loading/saving helpers. OpenCV is used only here,
// for file decoding and encoding; all processing is done by our own code.

#ifndef SRC_IMAGE_IO_H_
#define SRC_IMAGE_IO_H_

#include <cstdint>
#include <string>
#include <vector>

namespace gpu_pipeline {

// Interleaved 8-bit BGR image (3 bytes per pixel, row-major, no padding).
struct ColorImage {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> bgr;
};

// Single-channel 8-bit image (row-major, no padding).
struct GrayImage {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> pixels;
};

// Recursively lists image files (png, jpg, jpeg, tif, tiff, bmp, pgm, ppm)
// below `directory`, sorted by path. Returns an empty list if none exist.
std::vector<std::string> ListImageFiles(const std::string& directory);

// Loads any supported image as 3-channel BGR. Returns false on failure.
bool LoadColorImage(const std::string& path, ColorImage* image);

// Saves an image; the format is chosen from the file extension.
bool SaveColorImage(const std::string& path, const ColorImage& image);
bool SaveGrayImage(const std::string& path, const GrayImage& image);

// Creates a deterministic synthetic test image (gradients, rings, noise)
// so the pipeline can be exercised on very large inputs without downloads.
ColorImage MakeSyntheticImage(int width, int height, int seed);

// Returns the file name without directories or extension.
std::string FileStem(const std::string& path);

// Creates `directory` (and parents) if needed. Returns false on failure.
bool EnsureDirectory(const std::string& directory);

}  // namespace gpu_pipeline

#endif  // SRC_IMAGE_IO_H_
