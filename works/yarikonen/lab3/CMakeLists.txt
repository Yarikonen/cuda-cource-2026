cmake_minimum_required(VERSION 3.18)
project(lab3 LANGUAGES CXX CUDA)

find_package(PNG REQUIRED)
add_executable(submission src/main.cpp src/gpu.cu src/kernels.cu)
target_compile_features(submission PRIVATE cxx_std_17)
target_link_libraries(submission PRIVATE PNG::PNG)
set_target_properties(
  submission
  PROPERTIES CUDA_STANDARD 17
             CUDA_STANDARD_REQUIRED ON
             RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/$<0:>")
