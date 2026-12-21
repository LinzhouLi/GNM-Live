#include "export.cuh"
// Batched scalar reductions for one dynamic LM cost. Each contact, prior,
// motion term and the projected landmark residuals keep their own reduction.
// The output vectors for J^T r reuse the exact scaled contact values.
// Compile with --fmad=false. Keeping a stable reduction tree matters near
// the LM decision boundary, where a tiny change can alter the next frame.
#include <cuda_runtime.h>

namespace {
constexpr int kAnatomy = 8, kWall = 2, kProjection = 10;
constexpr int kExpression = 11, kHead = 12, kRotation = 13, kTranslation = 14;
constexpr int kVelocity = 15, kAcceleration = 16, kTerms = 17;
constexpr int kThreads = 256;
struct Groups {
    const float* value[kTerms];
    int count[kTerms];
    int start[kAnatomy + kWall];
    float scale[kAnatomy + kWall];
};

__device__ __forceinline__ float element(const Groups& g, int group, int i,
                                         const float* rotation_weights, const float* velocity_grad,
                                         const float* acceleration_grad, float* contacts,
                                         float* wall) {
    float x = g.value[group][i];
    if (group < kProjection) {
        x *= g.scale[group];
        float* out = group < kAnatomy ? contacts : wall;
        if (out) out[g.start[group] + i] = x;
    }
    if (group == kVelocity) return x * velocity_grad[i];
    if (group == kAcceleration) return x * acceleration_grad[i];
    float square = x * x;
    return group == kRotation ? square * rotation_weights[i] : square;
}

// Match the ordering of contiguous FP32 torch.sum in the validated Torch
// build. A row of length n > 128 is accumulated in four independent lanes.
// Short final vectors are folded into lane zero before combining the lanes.
__global__ void reduce_groups(const __grid_constant__ Groups groups,
                              const float* orientation_weights, const float* velocity_grad,
                              const float* acceleration_grad, float* contacts, float* wall,
                              float* result) {
    const int group = blockIdx.x, t = threadIdx.x;
    const int n = groups.count[group];
    const int vector_width = n > 128 ? 4 : 1;
    const int vectors = n / vector_width;
    const int width = 1 << (31 - __clz(vectors));
    float local[4] = {};
    // All groups here contain at most 1,458 scalars, or 364 full vectors.
    // Each participating lane has one or two vectors to consume.
    if (t < width) {
        for (int vec = t; vec < vectors; vec += width) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < vector_width)
                    local[j] += element(groups, group, vec * vector_width + j, orientation_weights,
                                        velocity_grad, acceleration_grad, contacts, wall);
            }
        }
        int i = vectors * vector_width + t;
        if (i < n)
            local[0] += element(groups, group, i, orientation_weights, velocity_grad,
                                acceleration_grad, contacts, wall);
    }
    float x = ((local[0] + local[1]) + local[2]) + local[3];
    __shared__ float partial[kThreads];
    partial[t] = x;
    for (int stride = width / 2; stride >= 32; stride /= 2) {
        __syncthreads();
        if (t < stride) {
            x += partial[t + stride];
            partial[t] = x;
        }
    }
    if (t < 32) {
        for (int stride = 1; stride < min(width, 32); stride *= 2)
            x += __shfl_down_sync(0xffffffffu, x, stride);
        if (t == 0) result[group] = x;
    }
}

// Preserve the same addition order for nonlinear scoring on every candidate.
__global__ void combine(const float* sums, float expression_weight, float pose_weight,
                        const float* shift_weight, const float* identity_cost, float* total) {
    float value = sums[kProjection];
#pragma unroll
    for (int i = 0; i < kAnatomy; ++i) value += sums[i];
    value += sums[kExpression] * expression_weight;
    value += sums[kHead] * pose_weight;
    float motion = sums[kRotation] + sums[kTranslation] * (*shift_weight);
    motion += sums[kVelocity];
    motion += sums[kAcceleration];
    value += motion;
    value += *identity_cost;
    value += sums[kAnatomy];
    value += sums[kAnatomy + 1];
    *total = value;
}
}  // namespace

GNM_EXPORT int residual_cost(
    cudaStream_t stream, const Groups* groups, const float* orientation_weights,
    const float* velocity_grad, const float* acceleration_grad, float expression_weight,
    float pose_weight, const float* shift_weight, const float* identity_cost, float* contacts,
    float* wall, float* sums, float* total) {
    for (int i = 0; i < kTerms; ++i)
        if (groups->count[i] <= 0 || groups->count[i] > 1458) return cudaErrorInvalidValue;
    reduce_groups<<<kTerms, kThreads, 0, stream>>>(*groups, orientation_weights, velocity_grad,
                                                   acceleration_grad, contacts, wall, sums);
    combine<<<1, 1, 0, stream>>>(sums, expression_weight, pose_weight, shift_weight, identity_cost,
                                 total);
    return cudaGetLastError();
}
