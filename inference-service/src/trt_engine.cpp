#include "trt_engine.h"

#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime_api.h>

#include <cassert>
#include <cstring>
#include <fstream>
#include <iterator>

namespace {

class Logger : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char *msg) noexcept override {
    if (severity <= Severity::kWARNING) {
      fprintf(stderr, "[TRT][%s] %s\n", SeverityName(severity), msg);
    }
  }

 private:
  static const char *SeverityName(Severity s) {
    switch (s) {
      case Severity::kINTERNAL_ERROR: return "INTERNAL_ERROR";
      case Severity::kERROR: return "ERROR";
      case Severity::kWARNING: return "WARNING";
      case Severity::kINFO: return "INFO";
      case Severity::kVERBOSE: return "VERBOSE";
    }
    return "?";
  }
};

Logger &gLogger() {
  static Logger logger;
  return logger;
}

size_t DataTypeSize(nvinfer1::DataType t) {
  switch (t) {
    case nvinfer1::DataType::kFLOAT: return 4;
    case nvinfer1::DataType::kHALF: return 2;
    case nvinfer1::DataType::kINT8: return 1;
    case nvinfer1::DataType::kINT32: return 4;
    case nvinfer1::DataType::kBOOL: return 1;
    case nvinfer1::DataType::kUINT8: return 1;
    default: return 4;
  }
}

int64_t VolumeOf(const std::vector<int64_t> &dims) {
  int64_t v = 1;
  for (int64_t d : dims) v *= d;
  return v;
}

}  // namespace

bool ReadEngineFile(const std::string &path, std::vector<uint8_t> &data, std::string &err) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    err = "cannot open engine file: " + path;
    return false;
  }
  data.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  if (data.size() < 8) {
    err = "engine file too small: " + path;
    return false;
  }

  // Ultralytics prepends [4-byte LE JSON length][JSON metadata][TRT plan].
  // Detect it: length must be plausible and followed by '{'.
  uint32_t metaLen = 0;
  std::memcpy(&metaLen, data.data(), 4);
  if (metaLen > 0 && metaLen < 4 * 1024 * 1024 &&
      data.size() > 4 + metaLen + 4 && data[4] == '{') {
    fprintf(stderr, "[info] engine has Ultralytics metadata header (%u bytes), skipping\n", metaLen);
    data.erase(data.begin(), data.begin() + 4 + metaLen);
  }
  return true;
}

TrtEngine::~TrtEngine() {
  if (stream_) cudaStreamDestroy(stream_);
  if (inputDevice_) cudaFree(inputDevice_);
  if (outputDevice_) cudaFree(outputDevice_);
}

bool TrtEngine::load(const std::string &enginePath, std::string &err) {
  std::vector<uint8_t> plan;
  if (!ReadEngineFile(enginePath, plan, err)) return false;

  if (!initLibNvInferPlugins(&gLogger(), "")) {
    err = "initLibNvInferPlugins failed";
    return false;
  }

  runtime_.reset(nvinfer1::createInferRuntime(gLogger()));
  if (!runtime_) {
    err = "createInferRuntime failed";
    return false;
  }
  engine_.reset(runtime_->deserializeCudaEngine(plan.data(), plan.size()));
  if (!engine_) {
    err = "deserializeCudaEngine failed (is this a valid TensorRT engine for this GPU?)";
    return false;
  }
  context_.reset(engine_->createExecutionContext());
  if (!context_) {
    err = "createExecutionContext failed";
    return false;
  }

  bindings_.clear();
  const int n = engine_->getNbBindings();
  bindings_.resize(n);
  for (int i = 0; i < n; ++i) {
    auto &b = bindings_[i];
    b.name = engine_->getBindingName(i);
    b.isInput = engine_->bindingIsInput(i);
    nvinfer1::Dims dims = engine_->getBindingDimensions(i);
    for (int j = 0; j < dims.nbDims; ++j) b.dims.push_back(dims.d[j]);
    b.dtype = engine_->getBindingDataType(i);
    b.bytes = static_cast<size_t>(VolumeOf(b.dims)) * DataTypeSize(b.dtype);
  }

  for (auto &b : bindings_) {
    if (b.isInput) input_ = &b;
    else output_ = &b;
  }
  if (!input_ || !output_) {
    err = "engine must have exactly one input and one output tensor";
    return false;
  }
  if (cudaMalloc(&inputDevice_, input_->bytes) != cudaSuccess ||
      cudaMalloc(&outputDevice_, output_->bytes) != cudaSuccess) {
    err = "cudaMalloc failed";
    return false;
  }
  if (cudaStreamCreate(&stream_) != cudaSuccess) {
    err = "cudaStreamCreate failed";
    return false;
  }
  return true;
}

int64_t TrtEngine::inputVolume() const {
  return input_ ? VolumeOf(input_->dims) : 0;
}

int64_t TrtEngine::outputVolume() const {
  return output_ ? VolumeOf(output_->dims) : 0;
}

bool TrtEngine::infer(const float *inputHost, float *outputHost, std::string &err) {
  if (!context_) {
    err = "engine not loaded";
    return false;
  }
  cudaError_t ce = cudaMemcpyAsync(inputDevice_, inputHost, input_->bytes,
                                   cudaMemcpyHostToDevice, stream_);
  if (ce != cudaSuccess) {
    err = std::string("cudaMemcpyAsync H2D: ") + cudaGetErrorString(ce);
    return false;
  }

  // Bindings ordered by engine binding index.
  void *bindings[2];
  bindings[engine_->getBindingIndex(input_->name.c_str())] = inputDevice_;
  bindings[engine_->getBindingIndex(output_->name.c_str())] = outputDevice_;

  if (!context_->enqueueV2(bindings, stream_, nullptr)) {
    err = "enqueueV2 failed";
    return false;
  }

  ce = cudaMemcpyAsync(outputHost, outputDevice_, output_->bytes,
                       cudaMemcpyDeviceToHost, stream_);
  if (ce != cudaSuccess) {
    err = std::string("cudaMemcpyAsync D2H: ") + cudaGetErrorString(ce);
    return false;
  }
  ce = cudaStreamSynchronize(stream_);
  if (ce != cudaSuccess) {
    err = std::string("cudaStreamSynchronize: ") + cudaGetErrorString(ce);
    return false;
  }
  return true;
}

bool TrtEngine::inferFromDevice(const float *inputDevice, float *outputHost,
                                std::string &err) {
  if (!context_) {
    err = "engine not loaded";
    return false;
  }
  void *bindings[2];
  bindings[engine_->getBindingIndex(input_->name.c_str())] =
      const_cast<float *>(inputDevice);
  bindings[engine_->getBindingIndex(output_->name.c_str())] = outputDevice_;

  if (!context_->enqueueV2(bindings, stream_, nullptr)) {
    err = "enqueueV2 failed";
    return false;
  }
  cudaError_t ce = cudaMemcpyAsync(outputHost, outputDevice_, output_->bytes,
                                   cudaMemcpyDeviceToHost, stream_);
  if (ce != cudaSuccess) {
    err = std::string("cudaMemcpyAsync D2H: ") + cudaGetErrorString(ce);
    return false;
  }
  ce = cudaStreamSynchronize(stream_);
  if (ce != cudaSuccess) {
    err = std::string("cudaStreamSynchronize: ") + cudaGetErrorString(ce);
    return false;
  }
  return true;
}
