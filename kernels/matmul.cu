#include <cuda_runtime.h>

#define BLOCK_SIZE 16
#define TM 8
#define TN 8

extern "C" {

__global__ void tiled_register_matmul(const float* __restrict__ A, 
                                      const float* __restrict__ B, 
                                      float* __restrict__ C, 
                                      int M, int N, int K) {

    __shared__ float s_A[BLOCK_SIZE * TM][BLOCK_SIZE];
    __shared__ float s_B[BLOCK_SIZE][BLOCK_SIZE * TN];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;

    float r_C[TM][TN] = {0.0f};

    for (int ph = 0; ph < (K + BLOCK_SIZE - 1) / BLOCK_SIZE; ++ph) {
        for (int i = 0; i < TM; ++i) {
            int global_row = by * BLOCK_SIZE * TM + ty * TM + i;
            int global_col = ph * BLOCK_SIZE + tx;
            if (global_row < M && global_col < K) {
                s_A[ty * TM + i][tx] = A[global_row * K + global_col];
            } else {
                s_A[ty * TM + i][tx] = 0.0f;
            }
        }

        for (int j = 0; j < TN; ++j) {
            int global_row = ph * BLOCK_SIZE + ty;
            int global_col = bx * BLOCK_SIZE * TN + tx * TN + j;
            if (global_row < K && global_col < N) {
                s_B[ty][tx * TN + j] = B[global_row * N + global_col];
            } else {
                s_B[ty][tx * TN + j] = 0.0f;
            }
        }
        __syncthreads();

        for (int k = 0; k < BLOCK_SIZE; ++k) {

            float r_A[TM];
            float r_B[TN];

            for (int i = 0; i < TM; ++i) {r_A[i] = s_A[ty * TM + i][k];}
            for (int j = 0; j < TN; ++j) {r_B[j] = s_B[k][tx * TN + j];}
            for (int i = 0; i < TM; ++i) {
                for (int j = 0; j < TN; ++j) {
                    r_C[i][j] += r_A[i] * r_B[j];
                }
            }
        }

        __syncthreads();
    }

    for (int i = 0; i < TM; ++i) {
        for (int j = 0; j < TN; ++j) {
            int global_row = by * BLOCK_SIZE * TM + ty * TM + i;
            int global_col = bx * BLOCK_SIZE * TN + tx * TN + j;
            if (global_row < M && global_col < N) {
                C[global_row * N + global_col] = r_C[i][j];
            }
        }
    }
 } 
}