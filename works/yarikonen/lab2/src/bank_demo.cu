#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void sum_tile(const float *input, float *output, unsigned stride, bool columns) {
    __shared__ float tile[32][33];
    float *flat = &tile[0][0];
    const unsigned lane = threadIdx.x;
    const unsigned base = blockIdx.x * 1024u;
    for (unsigned r = 0; r < 32u; ++r) {
        flat[r * stride + lane] = input[base + r * 32u + lane];
    }
    __syncthreads();
    float sum = 0.0f;
    for (unsigned rep = 0; rep < 64u; ++rep) {
        if (columns) {
            for (unsigned r = 0; r < 32u; ++r) {
                sum += flat[((r + rep) & 31u) * stride + lane];
            }
        } else {
            for (unsigned r = 0; r < 32u; ++r) {
                sum += flat[lane * stride + ((r + rep) & 31u)];
            }
        }
    }
    output[blockIdx.x * 32u + lane] = sum;
}

struct Config {
    const char *name;
    unsigned stride;
    bool columns;
};

float expected(const std::vector<float> &input, unsigned tile, unsigned lane, bool columns) {
    float sum = 0.0f;
    for (unsigned r = 0; r < 32u; ++r) {
        sum += columns ? input[tile * 1024u + r * 32u + lane]
                       : input[tile * 1024u + lane * 32u + r];
    }
    return sum * 64.0f;
}

} // namespace

int main() {
    constexpr int tiles = 8192;
    constexpr int launches = 100;
    constexpr unsigned lanes = 32u;

    std::vector<float> input(static_cast<std::size_t>(tiles) * 1024);
    std::vector<float> output(static_cast<std::size_t>(tiles) * lanes);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(i % 1024) * 0.25f;
    }

    const auto in_bytes = input.size() * sizeof(float);
    const auto out_bytes = output.size() * sizeof(float);
    float *d_input = nullptr;
    float *d_output = nullptr;
    check(cudaMalloc(&d_input, in_bytes));
    check(cudaMalloc(&d_output, out_bytes));
    check(cudaMemcpy(d_input, input.data(), in_bytes, cudaMemcpyHostToDevice));

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));

    const Config configs[] = {
        {"stride=32 columns", 32, true},
        {"stride=32 rows", 32, false},
        {"stride=33 columns", 33, true},
        {"stride=33 rows", 33, false},
    };
    for (const auto &config : configs) {
        sum_tile<<<tiles, lanes>>>(d_input, d_output, config.stride, config.columns);
    }
    check(cudaGetLastError());

    bool all_correct = true;
    for (const auto &config : configs) {
        check(cudaMemset(d_output, 0xff, out_bytes));
        check(cudaEventRecord(start));
        for (int i = 0; i < launches; ++i) {
            sum_tile<<<tiles, lanes>>>(d_input, d_output, config.stride, config.columns);
        }
        check(cudaGetLastError());
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        float ms = 0;
        check(cudaEventElapsedTime(&ms, start, stop));

        check(cudaMemcpy(output.data(), d_output, out_bytes, cudaMemcpyDeviceToHost));
        bool correct = true;
        for (int tile = 0; tile < tiles && correct; ++tile) {
            for (unsigned lane = 0; lane < lanes; ++lane) {
                if (output[tile * lanes + lane] != expected(input, tile, lane, config.columns)) {
                    correct = false;
                    break;
                }
            }
        }
        all_correct = all_correct && correct;
        std::printf("%s: %.2f us/launch; %s\n", config.name, ms * 1000 / launches,
                    correct ? "PASS" : "FAIL");
    }

    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    check(cudaFree(d_output));
    check(cudaFree(d_input));
    return all_correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
