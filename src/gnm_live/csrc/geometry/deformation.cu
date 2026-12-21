#include "export.cuh"
// Geometry for the four-joint GNM v4 head. Coordinates are metres, rotations
// are local additive axis-angle vectors. Every kernel uses the caller's stream.
#include <cuda_runtime.h>

#include <cstdint>

namespace {
constexpr int kExpressionCount = 383;
constexpr int kIdentityCount = 253;
constexpr int kJointCount = 4;
constexpr int kRotationOffset = kExpressionCount;
constexpr int kTranslationOffset = kRotationOffset + 3 * kJointCount;
constexpr int kDynamicCount = kTranslationOffset + 3;
constexpr int kBlockSize = 256;
constexpr int kWarpSize = 32;
constexpr int kWarpCount = kBlockSize / kWarpSize;
using Index = int64_t;
using Point = float3;
struct Rotation {
  Point row[3];
};
struct Joint {
  Rotation rotation;
  Point pivot;
};

__device__ Point operator+(Point a, Point b) {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}
__device__ Point operator-(Point a, Point b) {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}
__device__ Point operator*(Point a, float s) {
  return {a.x * s, a.y * s, a.z * s};
}
__device__ float dot(Point a, Point b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ Point cross(Point a, Point b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__device__ Point axis(int index) {
  return {float(index == 0), float(index == 1), float(index == 2)};
}
__device__ Point rotate(const Rotation& rotation, Point p) {
  return {dot(rotation.row[0], p), dot(rotation.row[1], p),
          dot(rotation.row[2], p)};
}
__device__ int parent(int bone) { return bone == 0 ? -1 : bone == 1 ? 0 : 1; }
__device__ float warpSum(float value) {
  for (int step = 16; step; step /= 2)
    value += __shfl_down_sync(0xffffffff, value, step);
  return value;
}
__device__ Point blockSum(Point local) {
  __shared__ Point partial[kWarpCount];
  const int lane = threadIdx.x % kWarpSize;
  Point sum = {warpSum(local.x), warpSum(local.y), warpSum(local.z)};
  if (lane == 0) partial[threadIdx.x / kWarpSize] = sum;
  __syncthreads();
  if (threadIdx.x < kWarpSize) {
    Point value = lane < kWarpCount ? partial[lane] : Point{};
    Point total = {warpSum(value.x), warpSum(value.y), warpSum(value.z)};
    if (lane == 0) partial[0] = total;
  }
  __syncthreads();
  return partial[0];
}
// Basis is [item, xyz, coefficient]. Adjacent lanes read adjacent coefficients.
__device__ Point direction(const float* basis, int item, int count,
                           int column) {
  const float* start = basis + item * 3 * count + column;
  return {start[0], start[count], start[2 * count]};
}
__global__ void canonicalKernel(int vertices, const Point* base,
                                const float* vertexBasis, const Point* centers,
                                const float* jointBasis, const float* identity,
                                Point* neutral, Point* joints) {
  const int item = blockIdx.x;
  const bool isJoint = item >= vertices;
  const int index = isJoint ? item - vertices : item;
  Point offset = {};
  if (threadIdx.x < kIdentityCount)
    offset = direction(isJoint ? jointBasis : vertexBasis, index,
                       kIdentityCount, threadIdx.x) *
             identity[threadIdx.x];
  Point sum = blockSum(offset);
  if (threadIdx.x == 0)
    (isJoint ? joints : neutral)[index] =
        (isJoint ? centers : base)[index] + sum;
}

// Exp(w) and its left Jacobian applied to a coordinate axis, stable at zero.
__device__ Point rodrigues(Point w, Point value, bool derivative) {
  float square = dot(w, w), theta = sqrtf(square);
  float sineRatio, cosineRatio, thirdRatio;
  if (square < 1.e-4f) {
    sineRatio = 1.f - square / 6.f;
    cosineRatio = .5f - square / 24.f;
    thirdRatio = 1.f / 6.f - square / 120.f;
  } else {
    sineRatio = sinf(theta) / theta;
    cosineRatio = (1.f - cosf(theta)) / square;
    thirdRatio = (1.f - sineRatio) / square;
  }
  Point first = cross(w, value);
  return value + first * (derivative ? cosineRatio : sineRatio) +
         cross(w, first) * (derivative ? thirdRatio : cosineRatio);
}
__device__ Point worldVector(const float* state, int bone, Point p) {
  for (int current = bone; current >= 0; current = parent(current)) {
    const float* w = state + kRotationOffset + 3 * current;
    p = rodrigues({w[0], w[1], w[2]}, p, false);
  }
  return p;
}
// One block per frame. The tree has depth three. Joint derivatives do not
// depend on the vertex and are shared by every vertex of this frame.
__global__ void skeletonKernel(const float* dynamic, const Point* centers,
                               const float* jointBasis, Joint* transforms,
                               Point* axes, Point* identityOffsets) {
  const int frame = blockIdx.x, column = threadIdx.x;
  const float* state = dynamic + frame * kDynamicCount;
  __shared__ Joint joints[kJointCount];
  if (column < 3 * kJointCount) {
    const int bone = column / 3, component = column % 3;
    const Point unit = axis(component);
    const Point rotated = worldVector(state, bone, unit);
    for (int row = 0; row < 3; ++row)
      reinterpret_cast<float*>(&joints[bone].rotation.row[row])[component] =
          dot(axis(row), rotated);
    if (axes) {
      const float* w = state + kRotationOffset + 3 * bone;
      const Point local = rodrigues({w[0], w[1], w[2]}, unit, true);
      axes[frame * 3 * kJointCount + column] =
          worldVector(state, parent(bone), local);
    }
  }
  __syncthreads();
  if (column < kJointCount) {
    const float* shift = state + kTranslationOffset;
    Point pivot = centers[0] + Point{shift[0], shift[1], shift[2]};
    for (int child = column; child > 0; child = parent(child)) {
      int ancestor = parent(child);
      pivot = pivot + rotate(joints[ancestor].rotation,
                             centers[child] - centers[ancestor]);
    }
    transforms[frame * kJointCount + column] = {joints[column].rotation, pivot};
  }
  if (!identityOffsets || column >= kIdentityCount) return;
  // d(pivot_j - Q_j * center_j)/d identity. Rotations are independent of shape.
  Point pivotDerivative[kJointCount];
  for (int bone = 0; bone < kJointCount; ++bone) {
    int ancestor = parent(bone);
    Point centerDerivative =
        direction(jointBasis, bone, kIdentityCount, column);
    pivotDerivative[bone] =
        bone == 0
            ? centerDerivative
            : pivotDerivative[ancestor] +
                  rotate(joints[ancestor].rotation,
                         centerDerivative - direction(jointBasis, ancestor,
                                                      kIdentityCount, column));
    identityOffsets[(frame * kJointCount + bone) * kIdentityCount + column] =
        pivotDerivative[bone] - rotate(joints[bone].rotation, centerDerivative);
  }
}

struct SkinInputs {
  int vertices;
  const Point *neutral, *centers;
  const float *expressionBasis, *identityBasis, *dynamic;
  const int2* boneIndices;
  const float2* weights;
  const Joint* transforms;
  const Point *axes, *identityOffsets;
  Point* posed;
  float* jacobian;
};

template <int Columns>
__global__ void skinKernel(SkinInputs model) {
  const int vertex = blockIdx.x, frame = blockIdx.y, lane = threadIdx.x;
  const int item = frame * model.vertices + vertex;
  const float* state = model.dynamic + frame * kDynamicCount;
  Point displacement = {};
  // Each lane owns at most two expression directions. Reuse both after
  // reduction.
  Point first =
      direction(model.expressionBasis, vertex, kExpressionCount, lane);
  displacement = first * state[lane];
  Point second = {};
  if (lane + kBlockSize < kExpressionCount) {
    second = direction(model.expressionBasis, vertex, kExpressionCount,
                       lane + kBlockSize);
    displacement = displacement + second * state[lane + kBlockSize];
  }
  Point bind = model.neutral[vertex] + blockSum(displacement);
  const int2 indices = model.boneIndices[vertex];
  const float2 weights = model.weights[vertex];
  const Joint* joints = model.transforms + frame * kJointCount;
  __shared__ Point transformed[2];
  if (lane < 2) {
    int bone = lane == 0 ? indices.x : indices.y;
    transformed[lane] =
        rotate(joints[bone].rotation, bind - model.centers[bone]) +
        joints[bone].pivot;
  }
  __syncthreads();
  if (lane == 0)
    model.posed[item] = transformed[0] * weights.x + transformed[1] * weights.y;
  if constexpr (Columns > 0) {
    for (int column = lane; column < Columns; column += kBlockSize) {
      Point derivative = {};
      if (column >= kTranslationOffset && column < kDynamicCount) {
        derivative = axis(column - kTranslationOffset);
      } else {
#pragma unroll
        for (int influence = 0; influence < 2; ++influence) {
          int bone = influence == 0 ? indices.x : indices.y;
          float weight = influence == 0 ? weights.x : weights.y;
          if (weight == 0) continue;
          Point contribution = {};
          if (column < kExpressionCount) {
            contribution = rotate(joints[bone].rotation,
                                  column < kBlockSize ? first : second);
          } else if (column < kTranslationOffset) {
            // A rotation moves descendants about the ancestor's world pivot.
            int angle = column - kRotationOffset, ancestor = angle / 3;
            for (int current = bone; current >= 0; current = parent(current)) {
              if (current == ancestor)
                contribution =
                    cross(model.axes[frame * 3 * kJointCount + angle],
                          transformed[influence] - joints[current].pivot);
            }
          } else {
            int identity = column - kDynamicCount;
            contribution = rotate(joints[bone].rotation,
                                  direction(model.identityBasis, vertex,
                                            kIdentityCount, identity)) +
                           model.identityOffsets[(frame * kJointCount + bone) *
                                                     kIdentityCount +
                                                 identity];
          }
          derivative = derivative + contribution * weight;
        }
      }
      float* output = model.jacobian + item * 3 * Columns + column;
      output[0] = derivative.x;
      output[Columns] = derivative.y;
      output[2 * Columns] = derivative.z;
    }
  }
}

struct Camera {
  Rotation rotation;
  Point translation;
  float fx, fy, cx, cy;
};
__global__ void projectionKernel(int vertices, int columns, bool fitFocal,
                                 const Point* posed,
                                 const float* geometryJacobian,
                                 const Index* landmarkIndices,
                                 const Camera* cameras, const float2* targets,
                                 const float* scales, float2* projected,
                                 float2* residual, float* rows) {
  const int landmark = blockIdx.x, view = blockIdx.y, frame = blockIdx.z;
  const int observation = (frame * gridDim.y + view) * gridDim.x + landmark;
  const int vertex = frame * vertices + landmarkIndices[landmark];
  const Camera camera = cameras[view];
  const Point position =
      rotate(camera.rotation, posed[vertex]) + camera.translation;
  const float depth =
      fabsf(position.z) < 1.e-7f ? copysignf(1.e-7f, position.z) : position.z;
  const float u = position.x / depth, v = position.y / depth,
              scale = scales[observation];
  if (threadIdx.x == 0) {
    const float2 uv = {camera.fx * u + camera.cx, camera.fy * v + camera.cy};
    projected[observation] = uv;
    residual[observation] = {(uv.x - targets[observation].x) * scale,
                             (uv.y - targets[observation].y) * scale};
  }
  if (!rows) return;
  const int width = columns + (fitFocal ? 2 : 0);
  for (int column = threadIdx.x; column < width; column += blockDim.x) {
    float dx = 0, dy = 0;
    if (column < columns) {
      const float* start = geometryJacobian + vertex * 3 * columns + column;
      Point change = rotate(camera.rotation,
                            {start[0], start[columns], start[2 * columns]});
      if (fabsf(position.z) < 1.e-7f) change.z = 0;
      dx = (change.x - u * change.z) * camera.fx / depth;
      dy = (change.y - v * change.z) * camera.fy / depth;
    } else if (column == columns)
      dx = u;
    else
      dy = v;
    rows[2 * observation * width + column] = dx * scale;
    rows[(2 * observation + 1) * width + column] = dy * scale;
  }
}
}  // namespace

#define EXPORT GNM_EXPORT int
EXPORT canonical(cudaStream_t stream, int vertices, const Point* base,
                 const float* vertexBasis, const Point* centers,
                 const float* jointBasis, const float* identity, Point* neutral,
                 Point* joints) {
  canonicalKernel<<<vertices + kJointCount, kBlockSize, 0, stream>>>(
      vertices, base, vertexBasis, centers, jointBasis, identity, neutral,
      joints);
  return cudaGetLastError();
}
EXPORT skeleton(cudaStream_t stream, int frames, const float* dynamic,
                const Point* centers, const float* jointBasis,
                Joint* transforms, Point* axes, Point* offsets) {
  skeletonKernel<<<frames, kBlockSize, 0, stream>>>(
      dynamic, centers, jointBasis, transforms, axes, offsets);
  return cudaGetLastError();
}
EXPORT skin(cudaStream_t stream, int frames, int vertices, int columns,
            const Point* neutral, const Point* centers,
            const float* expressionBasis, const float* identityBasis,
            const float* dynamic, const int2* boneIndices,
            const float2* weights, const Joint* transforms, const Point* axes,
            const Point* offsets, Point* posed, float* jacobian) {
  SkinInputs args = {vertices,      neutral, centers,     expressionBasis,
                     identityBasis, dynamic, boneIndices, weights,
                     transforms,    axes,    offsets,     posed,
                     jacobian};
  dim3 grid(vertices, frames);
  if (columns == 0)
    skinKernel<0><<<grid, kBlockSize, 0, stream>>>(args);
  else if (columns == kDynamicCount)
    skinKernel<kDynamicCount><<<grid, kBlockSize, 0, stream>>>(args);
  else if (columns == kDynamicCount + kIdentityCount)
    skinKernel<kDynamicCount + kIdentityCount>
        <<<grid, kBlockSize, 0, stream>>>(args);
  else
    return cudaErrorInvalidValue;
  return cudaGetLastError();
}
EXPORT project(cudaStream_t stream, int frames, int views, int landmarks,
               int vertices, int columns, int fitFocal, const Point* posed,
               const float* geometryJacobian, const Index* indices,
               const Camera* cameras, const float2* targets,
               const float* scales, float2* projected, float2* residual,
               float* rows) {
  dim3 grid(landmarks, views, frames);
  if (rows)
    projectionKernel<<<grid, kBlockSize, 0, stream>>>(
        vertices, columns, fitFocal, posed, geometryJacobian, indices, cameras,
        targets, scales, projected, residual, rows);
  else
    projectionKernel<<<grid, 32, 0, stream>>>(
        vertices, columns, fitFocal, posed, nullptr, indices, cameras, targets,
        scales, projected, residual, nullptr);
  return cudaGetLastError();
}
