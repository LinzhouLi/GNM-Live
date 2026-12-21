#include "export.cuh"
// FP32 single-frame normal equation assembly. Each thread owns exactly one
// coefficient or Hessian entry. Common CPU reference order is intentional.
#include <cuda_runtime.h>

#include <cstdint>
#define API GNM_EXPORT int

namespace {
constexpr int kExpression = 383;
constexpr int kRotation = 12;
constexpr int kPose = kExpression + 3;
constexpr int kTranslation = kExpression + kRotation;
constexpr int kDynamic = kTranslation + 3;
constexpr int kThreads = 256;
constexpr int kCount = kDynamic * kDynamic;

__global__ void add_motion(const float *action, const float *translation_delta,
                           const float *translation_precision, const float *velocity_gram,
                           const float *acceleration_gram, const float *velocity_gradient,
                           const float *acceleration_gradient, const float *rotation_hessian,
                           const float *rotation_gradient, float expression_precision,
                           float pose_precision, float *matrix, float *gradient) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= kCount) return;
    int row = i / kDynamic, col = i % kDynamic;
    if (row < kExpression && col < kExpression) {
        int j = row * kExpression + col;
        float value = matrix[i];
        if (row == col) value += expression_precision;
        matrix[i] = (value + velocity_gram[j]) + acceleration_gram[j];
    } else if (row >= kExpression && col >= kExpression && row < kTranslation &&
               col < kTranslation) {
        float value = matrix[i];
        if (row == col && row >= kPose && row < kPose + 3) value += pose_precision;
        matrix[i] = value + rotation_hessian[(row - kExpression) * kRotation + col - kExpression];
    } else if (row == col && row >= kTranslation) {
        matrix[i] += *translation_precision;
    }
    if (i < kDynamic) {
        float g = gradient[i];
        if (i < kExpression) {
            g += action[i] * expression_precision;
            g += velocity_gradient[i];
            g += acceleration_gradient[i];
        } else if (i < kTranslation) {
            if (i >= kPose && i < kPose + 3) g += action[i] * pose_precision;
            g += rotation_gradient[i - kExpression];
        } else {
            g += translation_delta[i - kTranslation] * *translation_precision;
        }
        gradient[i] = g;
    }
}

__global__ void apply_damping(float *matrix, const float *damping, float *penalty, float minimum,
                              float ridge) {
    int i = threadIdx.x;
    if (i >= kDynamic) return;
    float &diagonal = matrix[i * (kDynamic + 1)];
    float p = fmaxf(diagonal, minimum) * *damping + ridge;
    penalty[i] = p;
    diagonal += p;
}

__global__ void differences(const float *previous, const float *current,
                            const float *past_rotations, const float *rotations, float *velocity,
                            float *acceleration, float *translation, float *rotation) {
    int i = threadIdx.x;
    const float *last = previous + kDynamic;
    if (i < kExpression) {
        float v = current[i] - last[i];
        velocity[i] = v;
        acceleration[i] = v - (last[i] - previous[i]);
    }
    if (i < 3) translation[i] = current[kTranslation + i] - last[kTranslation + i];
    if (i < 36) rotation[i] = rotations[(i / 9) * 12 + i % 9] - past_rotations[36 + i];
}

// Pack the eight differently sized Jacobians directly into one J for cuBLAS.
struct Parts {
    const float *rows[8];
    int start[9];
    float scale[8];
};
__global__ void weight_and_join(Parts source, float *target) {
    int group = blockIdx.y;
    int row = source.start[group];
    int offset = blockIdx.x * blockDim.x + threadIdx.x;
    if (offset < source.start[group + 1] - row)
        target[row + offset] = source.rows[group][offset] * source.scale[group];
}
}  // namespace

API motion(cudaStream_t stream, const float *action, const float *translation_delta,
           const float *translation_precision, const float *velocity_gram,
           const float *acceleration_gram, const float *velocity_gradient,
           const float *acceleration_gradient, const float *rotation_hessian,
           const float *rotation_gradient, float expression_precision, float pose_precision,
           float *hessian, float *gradient) {
    add_motion<<<(kCount + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        action, translation_delta, translation_precision, velocity_gram, acceleration_gram,
        velocity_gradient, acceleration_gradient, rotation_hessian, rotation_gradient,
        expression_precision, pose_precision, hessian, gradient);
    return cudaGetLastError();
}
API damp(cudaStream_t stream, float *matrix, const float *damping, float *penalty, float minimum,
         float ridge) {
    apply_damping<<<1, 512, 0, stream>>>(matrix, damping, penalty, minimum, ridge);
    return cudaGetLastError();
}
API deltas(cudaStream_t stream, const float *previous, const float *current,
           const float *past_rotations, const float *rotations, float *velocity,
           float *acceleration, float *translation, float *rotation) {
    differences<<<1, 512, 0, stream>>>(previous, current, past_rotations, rotations, velocity,
                                       acceleration, translation, rotation);
    return cudaGetLastError();
}
API join(cudaStream_t stream, const Parts *parts, float *target, int largest) {
    weight_and_join<<<dim3((largest + kThreads - 1) / kThreads, 8), kThreads, 0, stream>>>(*parts,
                                                                                           target);
    return cudaGetLastError();
}
