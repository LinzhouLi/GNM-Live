#include "export.cuh"
// GLR-Large postprocessing. A single CTA contains the whole set of 729 points.
// The sorted precision is used only for the median. Output order never changes.
// Compile with --fmad=false to preserve the PyTorch FP32 coordinate convention.
#include <cuda_runtime.h>

namespace {
constexpr int kPoints = 729;
constexpr int kThreads = 1024;
constexpr int kWarp = 32;
constexpr unsigned kMask = 0xffffffffu;

struct Box {
    float lo_x, lo_y, hi_x, hi_y;

    __device__ Box reduce() const {
        Box b = *this;
#pragma unroll
        for (int step = 16; step; step >>= 1) {
            b.lo_x = fminf(b.lo_x, __shfl_down_sync(kMask, b.lo_x, step));
            b.lo_y = fminf(b.lo_y, __shfl_down_sync(kMask, b.lo_y, step));
            b.hi_x = fmaxf(b.hi_x, __shfl_down_sync(kMask, b.hi_x, step));
            b.hi_y = fmaxf(b.hi_y, __shfl_down_sync(kMask, b.hi_y, step));
        }
        return b;
    }

    __device__ float squared_diagonal() const {
        float w = hi_x - lo_x, h = hi_y - lo_y;
        return w * w + h * h;
    }
};

// A full sorting network fits in 4 KiB. Each stage reads its peer before
// writing either key. Warp shuffles handle all intra-warp comparisons.
__device__ float precision_median(float p, int count) {
    __shared__ float keys[kThreads];
    int i = threadIdx.x;
#pragma unroll
    for (int size = 2; size <= kThreads; size *= 2) {
#pragma unroll
        for (int bit = size / 2; bit; bit >>= 1) {
            float other;
            if (bit >= kWarp) {
                keys[i] = p;
                __syncthreads();
                other = keys[i ^ bit];
                __syncthreads();
            } else {
                other = __shfl_xor_sync(kMask, p, bit);
            }
            bool first = bool(i & size) == bool(i & bit);
            p = first ? fminf(p, other) : fmaxf(p, other);
        }
    }
    keys[i] = p;
    __syncthreads();
    // There is no valid weight when count == 0. Keep the read in bounds.
    return 0.5f * (keys[max(count - 1, 0) / 2] + keys[count / 2]);
}

__global__ void postprocess(const float2* xy, const float* variance, const float* roi,
                            const unsigned char* box_mask, int width, int height,
                            float target_scale, float2* pixels, float* weights, float4* next_box,
                            float2* raw, float* sigmas) {
    __shared__ Box crop_box[kWarp], valid_box[kWarp];
    __shared__ float diagonal;
    int i = threadIdx.x, lane = i % kWarp, warp = i / kWarp;
    float unit = 1.f / roi[2];
    float2 pt{};
    float sigma = 0.f;
    if (i < kPoints) {
        pt = xy[i];
        pt.x = pt.x * unit + roi[0];
        pt.y = pt.y * unit + roi[1];
        float v = variance[i];
        sigma = sqrtf(v < 0.f ? 0.f : v) * unit;
        raw[i] = pt;
        sigmas[i] = sigma;
    }
    bool finite = i < kPoints && isfinite(pt.x) && isfinite(pt.y);
    float noise = fmaxf(sigma, 1.e-3f);
    float p = 0.5f * (1.f / (noise * noise));
    bool valid = finite && isfinite(sigma) && pt.x >= 0.f && pt.y >= 0.f && pt.x < width &&
                 pt.y < height && p > 0.f && isfinite(p);
    const float inf = __int_as_float(0x7f800000);
    const Box point{pt.x, pt.y, pt.x, pt.y}, empty{inf, inf, -inf, -inf};
    // The crop keeps off-image head points. Neck points still count for fitting.
    const Box crop = (finite && box_mask[i] ? point : empty).reduce();
    const Box inside = (valid ? point : empty).reduce();
    if (lane == 0) {
        crop_box[warp] = crop;
        valid_box[warp] = inside;
    }
    int count = __syncthreads_count(valid);
    if (warp == 0) {
        Box view = crop_box[lane].reduce();
        Box face = valid_box[lane].reduce();
        if (lane == 0) {
            *next_box = {view.lo_x, view.lo_y, view.hi_x, view.hi_y};
            diagonal = face.squared_diagonal();
        }
    }
    float median = precision_median(valid ? p : inf, count);
    if (i < kPoints) {
        pixels[i] = valid ? pt : float2{};
        float scale = target_scale * (1.f / fmaxf(diagonal, 1.e-8f));
        weights[i] = valid && diagonal > 1.e-8f ? scale * sqrtf(sqrtf(p / median)) : 0.f;
    }
}
}  // namespace

GNM_EXPORT int observations_masked(
    cudaStream_t stream, const float2* xy, const float* variance, const float* roi,
    const unsigned char* box_mask, int width, int height, float scale, float2* pixels,
    float* weights, float4* next_box, float2* raw, float* sigmas) {
    postprocess<<<1, kThreads, 0, stream>>>(xy, variance, roi, box_mask, width, height, scale,
                                            pixels, weights, next_box, raw, sigmas);
    return cudaGetLastError();
}
