#pragma once

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// TRT 8.x objects use destroy() (deprecated but functional); keep a safe deleter.
struct InferDeleter {
  template <typename T>
  void operator()(T *obj) const {
    if (obj) {
      obj->destroy();
    }
  }
};

struct TrtBinding {
  std::string name;
  bool isInput = false;
  std::vector<int64_t> dims;
  nvinfer1::DataType dtype = nvinfer1::DataType::kFLOAT;
  size_t bytes = 0;
};

class TrtEngine {
 public:
  ~TrtEngine();

  // Loads an Ultralytics-style engine (optional 4-byte length + JSON metadata
  // header before the raw TRT plan). Falls back to treating the whole file as
  // a raw plan.
  bool load(const std::string &enginePath, std::string &err);

  // Runs inference with a host float NCHW input buffer and writes the first
  // output tensor to host memory. Synchronizes on the internal stream.
  bool infer(const float *inputHost, float *outputHost, std::string &err);

  // Like infer(), but the input tensor already lives in device memory (e.g.
  // written by a GPU preprocessor). Skips the H2D copy.
  bool inferFromDevice(const float *inputDevice, float *outputHost,
                       std::string &err);

  void *inputDevice() const { return inputDevice_; }

  const std::vector<TrtBinding> &bindings() const { return bindings_; }
  const TrtBinding *inputBinding() const { return input_; }
  const TrtBinding *outputBinding() const { return output_; }
  int64_t inputVolume() const;
  int64_t outputVolume() const;

 private:
  std::unique_ptr<nvinfer1::IRuntime, InferDeleter> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine, InferDeleter> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext, InferDeleter> context_;
  std::vector<TrtBinding> bindings_;
  TrtBinding *input_ = nullptr;
  TrtBinding *output_ = nullptr;

  void *inputDevice_ = nullptr;
  void *outputDevice_ = nullptr;
  cudaStream_t stream_ = nullptr;
};

// Reads an engine file, skipping an optional Ultralytics metadata header.
bool ReadEngineFile(const std::string &path, std::vector<uint8_t> &data, std::string &err);
