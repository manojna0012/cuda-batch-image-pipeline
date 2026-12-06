# Makefile for the GPU batch image pipeline.
#
#   make build    compile bin/gpu_pipeline.exe
#   make run      build, then run the default demo (same as ./run.sh)
#   make clean    remove build products and the output folder
#   make lint     run cpplint (pip install cpplint) on the sources
#
# Variables you can override:
#   NVCC=/path/to/nvcc          CUDA compiler (default: nvcc on PATH)
#   HOST_COMPILER=g++-12        host compiler nvcc should use
#   GENCODE="-arch=sm_75"       target GPU architecture(s)

NVCC          ?= nvcc
HOST_COMPILER ?=
GENCODE       ?=

# OpenCV is used only for reading/writing image files.
OPENCV_PKG    := $(shell pkg-config --exists opencv4 && echo opencv4 || echo opencv)
OPENCV_CFLAGS := $(shell pkg-config --cflags $(OPENCV_PKG))
OPENCV_LIBS   := -lopencv_core -lopencv_imgcodecs

ifneq ($(HOST_COMPILER),)
  CCBIN := -ccbin $(HOST_COMPILER)
endif

NVCCFLAGS := $(CCBIN) --std=c++17 -O2 $(GENCODE) -Wno-deprecated-gpu-targets \
             -Xcompiler -Wall -I. $(OPENCV_CFLAGS)
LDLIBS    := $(OPENCV_LIBS) -lnppif -lnppc

SRC_DIR   := src
BUILD_DIR := build
BIN       := bin/gpu_pipeline.exe

SOURCES := $(wildcard $(SRC_DIR)/*.cc) $(wildcard $(SRC_DIR)/*.cu)
OBJECTS := $(patsubst $(SRC_DIR)/%,$(BUILD_DIR)/%.o,$(SOURCES))
HEADERS := $(wildcard $(SRC_DIR)/*.h)

.PHONY: all build run clean lint

all: build

build: $(BIN)

$(BIN): $(OBJECTS)
	@mkdir -p $(dir $@)
	$(NVCC) $(CCBIN) $(GENCODE) -Wno-deprecated-gpu-targets -o $@ $^ $(LDLIBS)

$(BUILD_DIR)/%.cc.o: $(SRC_DIR)/%.cc $(HEADERS)
	@mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/%.cu.o: $(SRC_DIR)/%.cu $(HEADERS)
	@mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

run: build
	./run.sh

clean:
	rm -rf $(BUILD_DIR) $(BIN) output

lint:
	cpplint --root=. --extensions=cc,cu,h --recursive $(SRC_DIR)
