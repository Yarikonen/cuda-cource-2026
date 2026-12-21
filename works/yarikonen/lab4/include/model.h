#pragma once

#include <cuda_runtime.h>
#include <cudnn.h>

#include <cstddef>
#include <stdexcept>
#include <string>

constexpr int kHiddenSize = 16;

inline void CudaCheck(cudaError_t result, const char *operation) {
  if (result != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(result));
  }
}

struct DeviceMemory {
  float *data = nullptr;

  explicit DeviceMemory(std::size_t count) {
    CudaCheck(cudaMalloc(&data, count * sizeof(float)), "cudaMalloc");
  }

  ~DeviceMemory() { cudaFree(data); }
};

struct Parameters {
  DeviceMemory d_w1{kHiddenSize};
  DeviceMemory d_b1{kHiddenSize};
  DeviceMemory d_w2{kHiddenSize};
  DeviceMemory d_b2{1};
};

inline void CudnnCheck(cudnnStatus_t result) {
  if (result != CUDNN_STATUS_SUCCESS) {
    throw std::runtime_error(cudnnGetErrorString(result));
  }
}

struct TanhLayer {
  cudnnHandle_t handle = nullptr;
  cudnnTensorDescriptor_t tensor = nullptr;
  cudnnActivationDescriptor_t activation = nullptr;

  void Init() {
    CudnnCheck(cudnnCreate(&handle));
    CudnnCheck(cudnnCreateTensorDescriptor(&tensor));
    CudnnCheck(cudnnCreateActivationDescriptor(&activation));
    CudnnCheck(cudnnSetActivationDescriptor(activation, CUDNN_ACTIVATION_TANH,
                                            CUDNN_PROPAGATE_NAN, 0.0));
  }

  ~TanhLayer() {
    if (activation) {
      cudnnDestroyActivationDescriptor(activation);
    }
    if (tensor) {
      cudnnDestroyTensorDescriptor(tensor);
    }
    if (handle) {
      cudnnDestroy(handle);
    }
  }
};

void InitParameters(Parameters &params, unsigned seed);
void ForwardLinear1(const Parameters &params, const float *d_x, float *d_z,
                    int batch);
void ForwardTanh(const TanhLayer &layer, const float *d_z, float *d_h,
                 int batch);
void ForwardLinear2(const Parameters &params, const float *d_h,
                    float *d_prediction, int batch);

constexpr int kReduceThreads = 256;

// d_partial needs ceil(batch / kReduceThreads) floats, d_loss needs one.
void ReduceMean(const float *d_input, float *d_partial, float *d_loss,
                int batch);
void ComputeMse(const float *d_prediction, const float *d_target,
                float *d_errors, float *d_grad_y, float *d_partial,
                float *d_loss, int batch);

struct Buffers {
  DeviceMemory d_z, d_h, d_prediction, d_errors, d_grad_y, d_partial, d_grad_h,
      d_grad_z;
  explicit Buffers(int n)
      : d_z(n * kHiddenSize),
        d_h(n * kHiddenSize),
        d_prediction(n),
        d_errors(n),
        d_grad_y(n),
        d_partial((n + kReduceThreads - 1) / kReduceThreads),
        d_grad_h(n * kHiddenSize),
        d_grad_z(n * kHiddenSize) {}
};

void Forward(const Parameters &p, const TanhLayer &layer, Buffers &buf,
             const float *d_x, int n);
void Backward(const Parameters &p, const TanhLayer &layer, Buffers &buf,
              const float *d_x, Parameters &grad, int n);
void Update(Parameters &p, const Parameters &grad, float lr);
