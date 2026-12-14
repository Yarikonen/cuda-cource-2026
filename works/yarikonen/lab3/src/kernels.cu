#include "kernels.cuh"

namespace {

__device__ unsigned char Magnitude(int gx, int gy) {
  int value = static_cast<int>(sqrtf(gx * gx + gy * gy) + 0.5f);
  return min(value, 255);
}

__device__ unsigned char Sobel(const unsigned char *p, int stride) {
  const unsigned char *top = p - stride;
  const unsigned char *bottom = p + stride;
  int gx = top[1] - top[-1] + 2 * (p[1] - p[-1]) + bottom[1] - bottom[-1];
  int gy =
      bottom[-1] + 2 * bottom[0] + bottom[1] - top[-1] - 2 * top[0] - top[1];
  return Magnitude(gx, gy);
}

__device__ bool Border(int x, int y, int width, int height) {
  return x == 0 || y == 0 || x == width - 1 || y == height - 1;
}

__device__ unsigned char Pixel(const unsigned char *gray, int width, int height,
                               int x, int y) {
  return x >= 0 && x < width && y >= 0 && y < height ? gray[y * width + x] : 0;
}

__device__ void LoadTile(const unsigned char *gray, unsigned char *tile,
                         int width, int height, int x0, int y0, int stride,
                         int rows) {
  for (int j = threadIdx.y; j < rows; j += blockDim.y) {
    for (int i = threadIdx.x; i < stride; i += blockDim.x) {
      int x = x0 + i - 1;
      int y = y0 + j - 1;
      tile[j * stride + i] = Pixel(gray, width, height, x, y);
    }
  }
  __syncthreads();
}

__device__ void LoadStrip(const unsigned char *gray, unsigned char *tile,
                          int width, int height, int x0, int y0) {
  int stride = blockDim.x + 2;
  int rows = 8 * blockDim.y + 2;
  int tx = threadIdx.x;
  int ty = threadIdx.y;

  // Load full rows, including the top and bottom halo.
  for (int j = ty; j < rows; j += blockDim.y) {
    tile[j * stride + tx + 1] = Pixel(gray, width, height, x0 + tx, y0 + j - 1);
  }

  // Each participating thread fills both ends of a row.
  int tid = ty * blockDim.x + tx;
  for (int j = tid; j < rows; j += blockDim.x * blockDim.y) {
    int y = y0 + j - 1;
    tile[j * stride] = Pixel(gray, width, height, x0 - 1, y);
    tile[j * stride + stride - 1] =
        Pixel(gray, width, height, x0 + blockDim.x, y);
  }
  __syncthreads();
}

}  // namespace

__global__ void SobelGlobal(const unsigned char *gray, unsigned char *edges,
                            int width, int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  int i = y * width + x;
  edges[i] = Border(x, y, width, height) ? 0 : Sobel(gray + i, width);
}

__global__ void SobelShared(const unsigned char *gray, unsigned char *edges,
                            int width, int height) {
  extern __shared__ unsigned char tile[];
  int x0 = blockIdx.x * blockDim.x;
  int y0 = blockIdx.y * blockDim.y;
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int stride = blockDim.x + 2;
  LoadTile(gray, tile, width, height, x0, y0, stride, blockDim.y + 2);

  int x = x0 + tx;
  int y = y0 + ty;
  if (x >= width || y >= height) {
    return;
  }
  int center = (ty + 1) * stride + tx + 1;
  edges[y * width + x] =
      Border(x, y, width, height) ? 0 : Sobel(tile + center, stride);
}

__global__ void SobelShared1x8(const unsigned char *gray, unsigned char *edges,
                               int width, int height) {
  extern __shared__ unsigned char tile[];
  int x0 = blockIdx.x * blockDim.x;
  int y0 = blockIdx.y * blockDim.y * 8;
  LoadStrip(gray, tile, width, height, x0, y0);

  int x = x0 + threadIdx.x;
  int y = y0 + 8 * threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }

  int stride = blockDim.x + 2;
  int diff[10], sum[10];
#pragma unroll
  for (int j = 0; j < 10; ++j) {
    const unsigned char *p =
        tile + (8 * threadIdx.y + j) * stride + threadIdx.x + 1;
    diff[j] = p[1] - p[-1];
    sum[j] = p[-1] + 2 * p[0] + p[1];
  }

#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int row = y + j;
    if (row < height) {
      int gx = diff[j] + 2 * diff[j + 1] + diff[j + 2];
      int gy = sum[j + 2] - sum[j];
      edges[row * width + x] =
          Border(x, row, width, height) ? 0 : Magnitude(gx, gy);
    }
  }
}
