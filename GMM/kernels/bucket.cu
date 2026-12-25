// A CTA scores one activation, assigns eight priority bands and compacts
// indices in shared memory. Warp-local positions use ballot and popcount.
// Ties follow deterministic warp stripes. The last band can be truncated.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

constexpr int kThreads = 512;
constexpr int kWarps = kThreads / 32;
constexpr int kBands = 8;

template<int Rounds>
__global__ void bucket_order(const half* x, const float* scale,
                             const float* cuts, int* order, int n) {
    __shared__ int counts[kBands * kWarps];
    __shared__ int offsets[kBands * kWarps];
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int row = blockIdx.x * n;
    int position[Rounds];
    int band[Rounds];
    int seen[kBands] = {};
    const unsigned lower = (1u << lane) - 1;
    #pragma unroll
    for (int i = 0; i < Rounds; ++i) {
        const int col = i * kThreads + tid;
        const float score = col < n ? fabsf(__half2float(x[row+col])) * scale[col] : 0.f;
        int b = 0;
        #pragma unroll
        for (int j = 0; j < kBands-1; ++j) b += score < cuts[j];
        band[i] = b;
        position[i] = 0;
        #pragma unroll
        for (int j = 0; j < kBands; ++j) {
            unsigned mask = __ballot_sync(0xffffffff, col < n && b == j);
            if (j == b) position[i] = seen[j] + __popc(mask & lower);
            seen[j] += __popc(mask);
        }
    }
    #pragma unroll
    for (int b = 0; b < kBands; ++b) {
        if (lane == b) counts[b*kWarps+warp] = seen[b];
    }
    __syncthreads();
    // Warp zero performs an exclusive scan of 128 counts in four rounds.
    if (warp == 0) {
        int base = 0;
        #pragma unroll
        for (int p = 0; p < kBands*kWarps; p += 32) {
            int v = counts[p+lane];
            int prefix = v;
            #pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                int t = __shfl_up_sync(0xffffffff, prefix, d);
                if (lane >= d) prefix += t;
            }
            offsets[p+lane] = base + prefix - v;
            base += __shfl_sync(0xffffffff, prefix, 31);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < Rounds; ++i) {
        const int col = i*kThreads+tid;
        const int dst = offsets[band[i]*kWarps+warp]+position[i];
        if (col < n) order[row+dst] = col;
    }
}

extern "C" int compact(const half* x, const float* scale, const float* cuts,
                       int* order, int batch, int n, cudaStream_t stream) {
    if (n <= 2048) bucket_order<4><<<batch,kThreads,0,stream>>>(x,scale,cuts,order,n);
    else if (n <= 4096) bucket_order<8><<<batch,kThreads,0,stream>>>(x,scale,cuts,order,n);
    else if (n <= 6144) bucket_order<12><<<batch,kThreads,0,stream>>>(x,scale,cuts,order,n);
    else if (n <= 10240) bucket_order<20><<<batch,kThreads,0,stream>>>(x,scale,cuts,order,n);
    else if (n <= 16384) bucket_order<32><<<batch,kThreads,0,stream>>>(x,scale,cuts,order,n);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
