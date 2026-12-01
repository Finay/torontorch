#include <cuda_runtime.h>
#include <math.h>


extern "C" {
    __global__ void add(const float* a, const float* b, float* c, int N) {
        int threadI = blockIdx.x * blockDim.x + threadIdx.x;
        int stride = blockDim.x * gridDim.x;
        for (int i = threadI; i < N; i += stride) {
            c[i] = a[i] + b[i];
        }
    }

    __global__ void subtract(const float* a, const float* b, float* c, int N) {
        int threadI = blockIdx.x * blockDim.x + threadIdx.x;
        int stride = blockDim.x * gridDim.x;
        for (int i = threadI; i < N; i += stride) {
            c[i] = a[i] - b[i];
        }
    }

    __global__ void divide(const float* a, const float* b, float* c, int N) {
        int threadI = blockIdx.x * blockDim.x + threadIdx.x;
        int stride = blockDim.x * gridDim.x;
        for (int i = threadI; i < N; i += stride) {
            c[i] = a[i] / b[i];
        }
    }

    __global__ void multiply(const float* a, const float* b, float* c, int N) {
        int threadI = blockIdx.x * blockDim.x + threadIdx.x;
        int stride = blockDim.x * gridDim.x;
        for (int i = threadI; i < N; i += stride) {
            c[i] = a[i] * b[i];
        }
    }

    __global__ void dot(const float* a, const float* b, float* result, int N) {
        __shared__ float sdata[256];

        unsigned int tid = threadIdx.x;
        unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

        sdata[tid] = (idx < N) ? a[idx] * b[idx] : 0.0f;
        __syncthreads();

        for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) { sdata[tid] += sdata[tid + s]; }
            __syncthreads();
        }

        if (tid == 0) {
            atomicAdd(result, sdata[0]);
        }
    }

    __global__ void add_(float* a, const float* b, int N) {
        int threadI = blockIdx.x * blockDim.x + threadIdx.x;
        int stride = blockDim.x * gridDim.x;
        for (int i = threadI; i < N; i += stride) {
            a[i] += b[i];
        }
    }

    __global__ void subtract_(float* a, const float* b, int N) {
        int threadI = blockIdx.x * blockDim.x + threadIdx.x;
        int stride = blockDim.x * gridDim.x;
        for (int i = threadI; i < N; i += stride) {
            a[i] -= b[i];
        }
    }

    __global__ void sum(const float* a, float* totalSum, int N) {
        __shared__ float sdata[256];
        
        unsigned int tid = threadIdx.x;
        unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

        sdata[tid] = (idx < N) ? a[idx] : 0.0f;
        __syncthreads();

        for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) { sdata[tid] += sdata[tid + s];}
        __syncthreads();
        }

        if (tid == 0) {
            atomicAdd(totalSum, sdata[0]);
        }

    }

    __global__ void negate(const float* a, float* b, int N) {
        int threadI = blockIdx.x * blockDim.x + threadIdx.x;
        int stride = blockDim.x * gridDim.x;
        for (int i = threadI; i < N; i += stride) {
            b[i] = -a[i];
        }
    }

    __global__ void relu(const float* a, float* b, int N) {
        int threadI = blockIdx.x * blockDim.x + threadIdx.x;
        int stride = blockDim.x * gridDim.x;
        for (int i = threadI; i < N; i += stride) {
            b[i] = fmaxf(0.0f, a[i]);
        }
    }

    __global__ void expKernel(const float* a, float* b, int N) {
        int threadI = blockIdx.x * blockDim.x + threadIdx.x;
        int stride = blockDim.x * gridDim.x;
        for (int i = threadI; i < N; i += stride) {
            b[i] = expf(a[i]);
        }
    }

        __global__ void logKernel(const float* a, float* b, int N) {
        int threadI = blockIdx.x * blockDim.x + threadIdx.x;
        int stride = blockDim.x * gridDim.x;
        for (int i = threadI; i < N; i += stride) {
            b[i] = logf(a[i]);
        }
    }

    __global__ void reluBackward(const float* a, const float* grad, float* b, int N) {
        int threadI = blockIdx.x * blockDim.x + threadIdx.x;
        int stride = blockDim.x * gridDim.x;
        for (int i = threadI; i < N; i += stride) {
            b[i] = a[i] > 0.0f ? grad[i] : 0.0f;
        }
    }

}

