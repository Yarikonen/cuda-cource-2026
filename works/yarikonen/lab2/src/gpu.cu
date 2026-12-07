#include "gpu.hpp"
#include "kernels.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

using Clock = std::chrono::steady_clock;

void cuda_check(cudaError_t result, const char *operation) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
    }
}

void cublas_check(cublasStatus_t status, const char *operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": " + cublasGetStatusString(status));
    }
}

struct DeviceMemory {
    float *data = nullptr;
    ~DeviceMemory() {
        if (data) {
            cudaFree(data);
        }
    }
};

struct CublasHandle {
    cublasHandle_t handle = nullptr;
    CublasHandle() { cublas_check(cublasCreate(&handle), "create cuBLAS handle"); }
    ~CublasHandle() {
        if (handle) {
            cublasDestroy(handle);
        }
    }
};

struct KernelEvents {
    std::array<cudaEvent_t, 2> marks{};
    ~KernelEvents() {
        for (auto mark : marks) {
            if (mark) {
                cudaEventDestroy(mark);
            }
        }
    }

    void create() {
        for (auto &mark : marks) {
            cuda_check(cudaEventCreate(&mark), "cudaEventCreate");
        }
    }

    void record(unsigned i) const { cuda_check(cudaEventRecord(marks[i]), "cudaEventRecord"); }

    float duration() const {
        float value = 0;
        cuda_check(cudaEventElapsedTime(&value, marks[0], marks[1]), "cudaEventElapsedTime");
        return value;
    }
};

double ms(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

} // namespace

Output compute(const Input &input, Mode mode, unsigned tile, unsigned repeat) {
    Output out(input.m * input.n, 0.0f);
    if (input.m == 0 || input.n == 0 || input.k == 0) {
        return out;
    }

    constexpr auto int_max = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (mode == Mode::cublas && (input.m > int_max || input.k > int_max || input.n > int_max)) {
        throw std::runtime_error("cuBLAS mode requires dimensions within int range");
    }

    const auto bytesA = input.m * input.k * sizeof(float);
    const auto bytesB = input.k * input.n * sizeof(float);
    const auto bytesC = input.m * input.n * sizeof(float);
    const double flops = 2.0 * static_cast<double>(input.m) * input.k * input.n;

    DeviceMemory dA, dB, dC;
    if (repeat) {
        cuda_check(cudaFree(nullptr), "initialize CUDA");
    }
    const auto allocation_start = Clock::now();
    cuda_check(cudaMalloc(&dA.data, bytesA), "allocate a");
    cuda_check(cudaMalloc(&dB.data, bytesB), "allocate b");
    cuda_check(cudaMalloc(&dC.data, bytesC), "allocate c");
    const double allocation = ms(Clock::now() - allocation_start);

    std::optional<CublasHandle> blas;
    if (mode == Mode::cublas) {
        blas.emplace();
    }
    KernelEvents events;
    if (repeat) {
        events.create();
    }
    auto run_kernel = [&]() {
        if (mode == Mode::cublas) {
            const float alpha = 1.0f;
            const float beta = 0.0f;
            cublas_check(cublasSgemm(blas->handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                     static_cast<int>(input.n), static_cast<int>(input.m),
                                     static_cast<int>(input.k), &alpha, dB.data,
                                     static_cast<int>(input.n), dA.data,
                                     static_cast<int>(input.k), &beta, dC.data,
                                     static_cast<int>(input.n)),
                         "cuBLAS gemm");
        } else if (mode == Mode::naive) {
            const dim3 block(16, 16);
            const dim3 grid(static_cast<unsigned>((input.n + block.x - 1) / block.x),
                            static_cast<unsigned>((input.m + block.y - 1) / block.y));
            naive<<<grid, block>>>(dA.data, dB.data, dC.data, input.m, input.k, input.n);
        } else {
            const dim3 block(tile, tile);
            const dim3 grid(static_cast<unsigned>((input.n + 2 * tile - 1) / (2 * tile)),
                            static_cast<unsigned>((input.m + 2 * tile - 1) / (2 * tile)));
            const auto smem = 4 * tile * tile * sizeof(float);
            tiled<<<grid, block, smem>>>(dA.data, dB.data, dC.data, input.m, input.k, input.n,
                                         tile);
        }
        cuda_check(cudaGetLastError(), "launch kernel");
    };

    auto cycle = [&]() {
        cuda_check(cudaMemcpy(dA.data, input.hA.data(), bytesA, cudaMemcpyHostToDevice), "H2D a");
        cuda_check(cudaMemcpy(dB.data, input.hB.data(), bytesB, cudaMemcpyHostToDevice), "H2D b");
        cuda_check(cudaStreamSynchronize(nullptr), "complete H2D");
        run_kernel();
        cuda_check(cudaStreamSynchronize(nullptr), "complete kernel");
        cuda_check(cudaMemcpy(out.data(), dC.data, bytesC, cudaMemcpyDeviceToHost), "D2H c");
    };

    cycle();
    if (repeat) {
        const auto h2d_start = Clock::now();
        cuda_check(cudaMemcpy(dA.data, input.hA.data(), bytesA, cudaMemcpyHostToDevice), "H2D a");
        cuda_check(cudaMemcpy(dB.data, input.hB.data(), bytesB, cudaMemcpyHostToDevice), "H2D b");
        cuda_check(cudaStreamSynchronize(nullptr), "complete H2D");
        const double h2d_ms = ms(Clock::now() - h2d_start);

        events.record(0);
        for (unsigned i = 0; i < repeat; ++i) {
            run_kernel();
        }
        events.record(1);
        cuda_check(cudaStreamSynchronize(nullptr), "complete kernels");
        const double kernel_ms = events.duration() / repeat;

        const auto d2h_start = Clock::now();
        cuda_check(cudaMemcpy(out.data(), dC.data, bytesC, cudaMemcpyDeviceToHost), "D2H c");
        const double d2h_ms = ms(Clock::now() - d2h_start);

        const double gflops = kernel_ms > 0 ? flops / (kernel_ms * 1e6) : 0;
        std::cout << std::fixed << std::setprecision(6)
                  << "allocation_ms=" << allocation << " h2d_ms=" << h2d_ms
                  << " kernel_ms=" << kernel_ms << " d2h_ms=" << d2h_ms
                  << " gflops=" << gflops << '\n';
    }
    return out;
}
