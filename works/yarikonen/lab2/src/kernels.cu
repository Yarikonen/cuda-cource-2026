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

__global__ void __launch_bounds__(1024) tiled(const float *a, const float *b, float *c,
                                              std::size_t m, std::size_t k, std::size_t n,
                                              unsigned tile) {
    extern __shared__ float smem[];
    float *tileA = smem;
    float *tileB = smem + 4 * tile * tile;

    const unsigned rt = 4 * tile;
    const std::size_t row = static_cast<std::size_t>(blockIdx.y) * rt + threadIdx.y * 4;
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * rt + threadIdx.x * 4;
    float acc[4][4] = {};

    for (std::size_t base = 0; base < k; base += tile) {
        for (unsigned d = 0; d < 4; ++d) {
            const std::size_t aRow = static_cast<std::size_t>(blockIdx.y) * rt + threadIdx.y * 4 + d;
            const std::size_t aCol = base + threadIdx.x;
            tileA[(threadIdx.y * 4 + d) * tile + threadIdx.x] =
                aRow < m && aCol < k ? a[aRow * k + aCol] : 0.0f;
        }
        for (unsigned d = 0; d < 4; ++d) {
            const std::size_t bRow = base + threadIdx.y;
            const std::size_t bCol = static_cast<std::size_t>(blockIdx.x) * rt + threadIdx.x * 4 + d;
            tileB[threadIdx.y * rt + threadIdx.x * 4 + d] =
                bRow < k && bCol < n ? b[bRow * n + bCol] : 0.0f;
        }
        __syncthreads();
        for (unsigned t = 0; t < tile; ++t) {
            const float av[4] = {tileA[(threadIdx.y * 4 + 0) * tile + t],
                                 tileA[(threadIdx.y * 4 + 1) * tile + t],
                                 tileA[(threadIdx.y * 4 + 2) * tile + t],
                                 tileA[(threadIdx.y * 4 + 3) * tile + t]};
            const float bv[4] = {tileB[t * rt + threadIdx.x * 4 + 0],
                                 tileB[t * rt + threadIdx.x * 4 + 1],
                                 tileB[t * rt + threadIdx.x * 4 + 2],
                                 tileB[t * rt + threadIdx.x * 4 + 3]};
            for (unsigned u = 0; u < 4; ++u) {
                for (unsigned v = 0; v < 4; ++v) {
                    acc[u][v] += av[u] * bv[v];
                }
            }
        }
        __syncthreads();
    }
    for (unsigned u = 0; u < 4; ++u) {
        for (unsigned v = 0; v < 4; ++v) {
            const std::size_t r = row + u;
            const std::size_t s = col + v;
            if (r < m && s < n) {
                c[r * n + s] = acc[u][v];
            }
        }
    }
}
