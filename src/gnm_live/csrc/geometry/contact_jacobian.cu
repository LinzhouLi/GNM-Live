#include "export.cuh"
// GNM v4 residual Jacobians. C ABI for zero-copy PyTorch tensors on the calling
// stream.
#include <cuda_runtime.h>
#include <stdint.h>
#include "hull_batch.cuh"

#include <cmath>
#define API GNM_EXPORT int
using Index = int64_t;
constexpr int kMaxSupportVertices = 512;
using FloatInput = const float*;
__device__ inline float3 v3(FloatInput v) {
  return make_float3(v[0], v[1], v[2]);
}
__device__ inline float3 sub(float3 a, float3 frame) {
  return make_float3(a.x - frame.x, a.y - frame.y, a.z - frame.z);
}
__device__ inline float3 mul(float3 a, float t) {
  return make_float3(a.x * t, a.y * t, a.z * t);
}
__device__ inline float3 cross3(float3 a, float3 frame) {
  return make_float3(a.y * frame.z - a.z * frame.y,
                     a.z * frame.x - a.x * frame.z,
                     a.x * frame.y - a.y * frame.x);
}
__device__ inline float dot3(float3 a, float3 frame) {
  return a.x * frame.x + a.y * frame.y + a.z * frame.z;
}
__device__ inline float3 vertexColumn(FloatInput vertexJacobian, int i,
                                      int stride, int p) {
  FloatInput queryIndex = vertexJacobian + 3 * i * stride + p;
  return make_float3(queryIndex[0], queryIndex[stride], queryIndex[2 * stride]);
}
// Only active queries do parameter work. Equal support maxima and plane ties
// are averaged. Relative derivatives remove cancellation of the common
// translation.
__device__ __forceinline__ void deriveHullRow(
    int vertexCount, int columnCount, int queryCount, int planeCount,
    int supportCount, FloatInput vertexJacobian, FloatInput positions,
    const Index* triangles, const Index* vertices, const Index* query,
    FloatInput normals, FloatInput signs, FloatInput supports,
    FloatInput offsets, FloatInput planes, FloatInput maximumDistance,
    FloatInput residual, float* residualJacobian) {
  int frame = blockIdx.y, queryIndex = blockIdx.x,
      row = frame * queryCount + queryIndex;
  if (residual[row] >= 0 || maximumDistance[row] <= -1e8f)
    return;  // output initialized to zero
  vertexJacobian += frame * vertexCount * 3 * columnCount;
  positions += frame * vertexCount * 3;
  __shared__ int face, tiedPlanes, tiedVertices;
  __shared__ int activeVertices[kMaxSupportVertices];
  __shared__ int ids[3];
  __shared__ float3 firstEdgeGradient, secondEdgeGradient, norm;
  if (!threadIdx.x) {
    face = 0;
    tiedPlanes = 0;
  }
  __syncthreads();
  int start = 0;
  while (true) {
    if (!threadIdx.x) {
      int i = start;
      for (; i < planeCount &&
             planes[row * planeCount + i] != maximumDistance[row];
           ++i) {
      }
      face = i;
      if (i < planeCount) {
        tiedPlanes++;
        int j = frame * planeCount + i;
        tiedVertices = 0;
        float3 avg = {0, 0, 0};
        for (int k = 0; k < supportCount; k++)
          if (supports[j * supportCount + k] == offsets[j]) {
            int idx = vertices[k];
            activeVertices[tiedVertices++] = idx;
            float3 v = v3(positions + 3 * idx);
            avg.x += v.x;
            avg.y += v.y;
            avg.z += v.z;
          }
        // The all-degenerate fallback has no derivative.
        if (tiedVertices == 0) {
          tiedVertices = 1;
          activeVertices[0] = 0;
        }
        for (int c = 0; c < 3; c++) ids[c] = triangles[i * 3 + c];
        float3 p = v3(positions + ids[0] * 3);
        float3 e = sub(v3(positions + ids[1] * 3), p),
               f = sub(v3(positions + ids[2] * 3), p);
        float3 raw = cross3(e, f);
        float inv = rsqrtf(fmaxf(dot3(raw, raw), 1e-36f));
        float3 axis = mul(raw, inv);
        norm = v3(normals + 3 * j);
        float3 delta = sub(v3(positions + 3 * query[queryIndex]),
                           mul(avg, 1.f / tiedVertices));
        float3 y =
            mul(sub(delta, mul(axis, dot3(delta, axis))), inv * signs[j]);
        firstEdgeGradient = cross3(f, y);
        secondEdgeGradient = cross3(y, e);
      }
    }
    __syncthreads();
    if (face >= planeCount) break;
    start = face + 1;
    for (int column = threadIdx.x; column < columnCount; column += blockDim.x) {
      float3 base = vertexColumn(vertexJacobian, ids[0], columnCount, column);
      float derivative =
          dot3(firstEdgeGradient,
               sub(vertexColumn(vertexJacobian, ids[1], columnCount, column),
                   base)) +
          dot3(secondEdgeGradient,
               sub(vertexColumn(vertexJacobian, ids[2], columnCount, column),
                   base));
      float3 queryDerivative =
          vertexColumn(vertexJacobian, query[queryIndex], columnCount, column);
      float projectionSum = 0;
      for (int l = 0; l < tiedVertices; l++)
        projectionSum += dot3(
            norm,
            sub(queryDerivative, vertexColumn(vertexJacobian, activeVertices[l],
                                              columnCount, column)));
      residualJacobian[row * columnCount + column] +=
          derivative + projectionSum / tiedVertices;
    }
    __syncthreads();
  }
  if (tiedPlanes > 1)
    for (int column = threadIdx.x; column < columnCount; column += blockDim.x)
      residualJacobian[row * columnCount + column] /= tiedPlanes;
}
__global__ void hullJacobianKernel(
    int vertexCount, int columnCount, int queryCount, int planeCount,
    int supportCount, FloatInput vertexJacobian, FloatInput positions,
    const Index* triangles, const Index* vertices, const Index* query,
    FloatInput normals, FloatInput signs, FloatInput supports,
    FloatInput offsets, FloatInput planes, FloatInput maximumDistance,
    FloatInput residual, float* residualJacobian) {
  deriveHullRow(vertexCount, columnCount, queryCount, planeCount, supportCount,
                vertexJacobian, positions, triangles, vertices, query, normals,
                signs, supports, offsets, planes, maximumDistance, residual,
                residualJacobian);
}
API hull_j(cudaStream_t stream, int frameCount, int vertexCount,
           int columnCount, int queryCount, int planeCount, int supportCount,
           FloatInput vertexJacobian, FloatInput positions,
           const Index* triangles, const Index* vertices, const Index* query,
           FloatInput norm, FloatInput signs, FloatInput support,
           FloatInput offsets, FloatInput planes, FloatInput maximumDistance,
           FloatInput residual, float* residualJacobian) {
  if (supportCount > kMaxSupportVertices) return cudaErrorInvalidValue;
  hullJacobianKernel<<<dim3(queryCount, frameCount), 128, 0, stream>>>(
      vertexCount, columnCount, queryCount, planeCount, supportCount,
      vertexJacobian, positions, triangles, vertices, query, norm, signs,
      support, offsets, planes, maximumDistance, residual, residualJacobian);
  return cudaGetLastError();
}
// Chain each contact row through a sparse set of vertex gradients.
__global__ void sparseContactKernel(int vertexCount, int columnCount,
                                    int rowCount, int stencilSize,
                                    FloatInput vertexJacobian, const Index* ids,
                                    FloatInput weights,
                                    float* residualJacobian) {
  int row = blockIdx.x + blockIdx.y * rowCount;
  vertexJacobian += blockIdx.y * vertexCount * 3 * columnCount;
  for (int column = threadIdx.x; column < columnCount; column += blockDim.x) {
    float derivative = 0;
    for (int k = 0; k < stencilSize; ++k) {
      int i = row * stencilSize + k;
      derivative +=
          dot3(v3(weights + 3 * i),
               vertexColumn(vertexJacobian, ids[i], columnCount, column));
    }
    residualJacobian[row * columnCount + column] = derivative;
  }
}
API sparse_j(cudaStream_t stream, int frameCount, int vertexCount,
             int columnCount, int rowCount, int stencilSize,
             FloatInput vertexJacobian, const Index* ids, FloatInput weights,
             float* residualJacobian) {
  sparseContactKernel<<<dim3(rowCount, frameCount), 128, 0, stream>>>(
      vertexCount, columnCount, rowCount, stencilSize, vertexJacobian, ids,
      weights, residualJacobian);
  return cudaGetLastError();
}

__global__ void groupedHullRows(const __grid_constant__ HullBatch batch) {
  const auto& h = batch.groups[blockIdx.z];
  if (blockIdx.x >= h.queryCount) return;
  // One block owns one complete row. Inactive rows must also be zero.
  for (int i = threadIdx.x; i < h.columnCount; i += blockDim.x)
    h.jacobian[blockIdx.x * h.columnCount + i] = 0.f;
  __syncthreads();
  deriveHullRow(h.vertexCount, h.columnCount, h.queryCount, h.planeCount,
                h.supportCount, h.vertexJacobian, h.positions, h.triangles,
                h.vertices, h.query, h.normals, h.signs, h.supports, h.offsets,
                h.distances, h.maximum, h.residual, h.jacobian);
}

API grouped_hull_j(cudaStream_t stream, const HullBatch* batch,
                   int maxQueries) {
  for (const auto& h : batch->groups) {
    if (h.supportCount > kMaxSupportVertices || !h.vertexJacobian ||
        !h.jacobian)
      return cudaErrorInvalidValue;
  }
  groupedHullRows<<<dim3(maxQueries, 1, kHullGroups), 128, 0, stream>>>(*batch);
  return cudaGetLastError();
}
