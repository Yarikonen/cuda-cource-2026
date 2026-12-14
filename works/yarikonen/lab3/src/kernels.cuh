#pragma once
#include <cuda_runtime.h>

__global__ void SobelGlobal(const unsigned char *gray, unsigned char *edges,
                            int width, int height);
__global__ void SobelShared(const unsigned char *gray, unsigned char *edges,
                            int width, int height);

__global__ void SobelShared1x8(const unsigned char *gray, unsigned char *edges,
                               int width, int height);
