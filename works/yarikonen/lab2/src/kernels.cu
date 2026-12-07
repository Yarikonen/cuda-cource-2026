#include "kernels.cuh"

__global__ void naive(const float *a, const float *b, float *c, std::size_t m, std::size_t k,
                      std::size_t n) {
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t row = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (row >= m || col >= n) {
        return;
    }
    float sum = 0.0f;
    for (std::size_t t = 0; t < k; ++t) {
        sum += a[row * k + t] * b[t * n + col];
    }
    c[row * n + col] = sum;
}

__global__ void tiled(const float *a, const float *b, float *c, std::size_t m, std::size_t k,
                      std::size_t n, unsigned tile) {
    extern __shared__ float smem[];
    float *tileA = smem;
    float *tileB = smem + tile * tile;

    const std::size_t row = static_cast<std::size_t>(blockIdx.y) * tile + threadIdx.y;
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * tile + threadIdx.x;
    float sum = 0.0f;
    for (std::size_t base = 0; base < k; base += tile) {
        const std::size_t aCol = base + threadIdx.x;
        const std::size_t bRow = base + threadIdx.y;
        tileA[threadIdx.y * tile + threadIdx.x] = row < m && aCol < k ? a[row * k + aCol] : 0.0f;
        tileB[threadIdx.y * tile + threadIdx.x] = bRow < k && col < n ? b[bRow * n + col] : 0.0f;
        __syncthreads();
        const std::size_t width = tile < k - base ? tile : k - base;
        for (std::size_t t = 0; t < width; ++t) {
            sum += tileA[threadIdx.y * tile + t] * tileB[t * tile + threadIdx.x];
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        c[row * n + col] = sum;
    }
}
