cmake_minimum_required(VERSION 3.16)
project(hybrid_inspection_service LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

find_package(OpenCV REQUIRED COMPONENTS
  core imgproc imgcodecs videoio
  cudaimgproc cudaarithm cudawarping cudev)

# CUDA toolkit (Jetson: /usr/local/cuda-12.2)
set(CUDA_ROOT "/usr/local/cuda" CACHE PATH "CUDA toolkit root")
list(APPEND CMAKE_PREFIX_PATH ${CUDA_ROOT})
find_package(CUDA REQUIRED)

# TensorRT 8.6 (Jetson system packages: headers in /usr/include/aarch64-linux-gnu)
find_path(NVINFER_INCLUDE NvInfer.h PATHS
  /usr/include/aarch64-linux-gnu
  /usr/include/x86_64-linux-gnu
  /usr/include
  ${CUDA_ROOT}/include)
find_library(NVINFER_LIB nvinfer PATHS
  /usr/lib/aarch64-linux-gnu
  /usr/lib/x86_64-linux-gnu
  /usr/lib
  ${CUDA_ROOT}/lib64)
find_library(NVINFER_PLUGIN_LIB nvinfer_plugin PATHS
  /usr/lib/aarch64-linux-gnu
  /usr/lib/x86_64-linux-gnu
  /usr/lib
  ${CUDA_ROOT}/lib64)
find_library(CUDART_LIB cudart PATHS ${CUDA_ROOT}/lib64 /usr/local/cuda/lib64)

# MVS SDK (Hikvision GigE camera)
find_path(MVS_INCLUDE MvCameraControl.h PATHS /opt/MVS/include)
find_library(MVS_LIB MvCameraControl PATHS /opt/MVS/lib/aarch64)

if(NOT NVINFER_INCLUDE OR NOT NVINFER_LIB)
  message(FATAL_ERROR "TensorRT not found. Set NVINFER_INCLUDE/NVINFER_LIB or install libnvinfer-dev.")
endif()

add_executable(inference_demo
  src/main.cpp
  src/trt_engine.cpp
  src/preprocess.cpp
  src/postprocess.cpp)

add_executable(preprocess_test
  src/preprocess_test.cpp
  src/preprocess.cpp)

add_executable(camera_demo
  src/camera_demo.cpp
  src/trt_engine.cpp
  src/postprocess.cpp
  src/preprocess.cpp
  src/preprocess/gpu_preprocess.cpp
  src/capture/mvs_camera.cpp)

add_executable(service_main
  src/service_main.cpp
  src/trt_engine.cpp
  src/postprocess.cpp
  src/preprocess.cpp
  src/preprocess/gpu_preprocess.cpp
  src/capture/mvs_camera.cpp
  src/ipc/ipc_server.cpp)

target_include_directories(inference_demo PRIVATE
  src
  ${NVINFER_INCLUDE}
  ${CUDA_INCLUDE_DIRS})

target_link_libraries(inference_demo PRIVATE
  ${OpenCV_LIBS}
  ${NVINFER_LIB}
  ${NVINFER_PLUGIN_LIB}
  ${CUDART_LIB})

target_link_libraries(preprocess_test PRIVATE ${OpenCV_LIBS})

target_include_directories(camera_demo PRIVATE
  src
  ${NVINFER_INCLUDE}
  ${CUDA_INCLUDE_DIRS}
  ${MVS_INCLUDE})
target_link_libraries(camera_demo PRIVATE
  ${OpenCV_LIBS}
  ${NVINFER_LIB}
  ${NVINFER_PLUGIN_LIB}
  ${CUDART_LIB}
  ${MVS_LIB})
set_target_properties(camera_demo PROPERTIES
  BUILD_RPATH "/opt/MVS/lib/aarch64")

target_include_directories(service_main PRIVATE
  src
  ${NVINFER_INCLUDE}
  ${CUDA_INCLUDE_DIRS}
  ${MVS_INCLUDE})
target_link_libraries(service_main PRIVATE
  ${OpenCV_LIBS}
  ${NVINFER_LIB}
  ${NVINFER_PLUGIN_LIB}
  ${CUDART_LIB}
  ${MVS_LIB}
  pthread
  rt)
set_target_properties(service_main PROPERTIES
  BUILD_RPATH "/opt/MVS/lib/aarch64")

install(TARGETS inference_demo RUNTIME DESTINATION bin)
