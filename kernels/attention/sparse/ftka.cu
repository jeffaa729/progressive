// CUDA ABI for the upstream Twilight pruner and Flash-TopK Quest selector.
// CUDA 13 moved the CUB min/max functors into libcu++.
#include <cub/cub.cuh>
#if CUDART_VERSION >= 13000
#include <cuda/functional>
namespace cub {
using Max = cuda::maximum<>;
using Min = cuda::minimum<>;
}
#endif
#include "sampling.cuh"
#include "quest_gemv.cuh"

extern "C" int prune(float* probs, int* ids, int* counts, unsigned rows,
                     float threshold, unsigned width, cudaStream_t stream) {
    return flashinfer::sampling::TopPReturnIndices<float>(
        probs, ids, counts, nullptr, nullptr, rows, threshold, width, width, stream);
}

extern "C" int bounds(half* q, half* hi, half* lo, half* out, int* indices,
                      int* offsets, int* lens, int rows, cudaStream_t stream) {
    // Each query head addresses one list of 128-wide page bounds.
    int64_t strides[] = {128, 128, 128, 1};
    flashinfer::paged_kv_t<half, int> kv(
        1, 1, 128, rows, flashinfer::QKVLayout::kNHD, hi, lo, strides, indices, offsets, lens);
    return ftka::MaxPossibleSampleWithPagedKVCache<128, half, half, half, int>(
        q, kv, out, 1, stream);
}
