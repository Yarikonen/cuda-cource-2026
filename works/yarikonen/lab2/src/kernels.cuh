#pragma once

#include <cstddef>

__global__ void naive(const float *a, const float *b, float *c, std::size_t m, std::size_t k,
                      std::size_t n);
__global__ void tiled(const float *a, const float *b, float *c, std::size_t m, std::size_t k,
                      std::size_t n, unsigned tile);
