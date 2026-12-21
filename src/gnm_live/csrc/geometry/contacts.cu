#include "export.cuh"
// Fused local contact residuals and their sparse derivatives wrt mesh vertices.
#include <cuda_runtime.h>
#include <stdint.h>
#include "hull_batch.cuh"

#include <cmath>
#define API GNM_EXPORT int
using Index = int64_t;
using Point = float3;
constexpr int kLipColumns = 19;
constexpr int kLipRows = 5;
constexpr int kVerticesPerLip = kLipColumns * kLipRows;
constexpr int kPairCount = kLipRows * kVerticesPerLip;
constexpr int kLipResiduals = 2 * kLipColumns;
constexpr float kLipGapMeters = 0.0015f;
constexpr float kHalfPi = 1.5707963267948966f;
constexpr float kSqrtTwo = 1.41421356237f;
// Derivative scale of sqrt(2) sin(pi/2 * clamped gap / maximum gap).
constexpr float kLipSlope = 1480.96097939f;
__device__ Point operator+(Point a, Point b) {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}
__device__ Point operator-(Point a, Point b) {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}
__device__ Point operator*(Point a, float b) {
  return {a.x * b, a.y * b, a.z * b};
}
__device__ Point operator/(Point a, float b) {
  return {a.x / b, a.y / b, a.z / b};
}
__device__ float dot(Point a, Point b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ Point cross3(Point a, Point b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__device__ float norm(Point a) { return sqrtf(dot(a, a)); }
__device__ Point unit(Point a, float eps = 1e-12f) {
  return a / fmaxf(norm(a), eps);
}
__device__ Point unitVectorAdjoint(Point x, Point g) {
  float d = norm(x);
  Point vertexCount = unit(x);
  return d > 1e-12f ? (g - vertexCount * dot(g, vertexCount)) / d : g / 1e-12f;
}
__device__ Point angleGradientFirst(Point a, Point b, float angle) {
  return (a * dot(a, b) - b) / fmaxf(sinf(angle), 1e-12f);
}
__device__ float angle(Point a, Point b) {
  return atan2f(norm(cross3(a, b)), dot(a, b));
}
__global__ void eyes(int vertexCount, int sampleCount, const Point* mesh,
                     const Index* indices, float offset, int penetrationOnly,
                     float* residual, Point* gradients) {
  int frame = blockIdx.y, sampleIndex = blockIdx.x * blockDim.x + threadIdx.x;
  if (sampleIndex >= sampleCount) return;
  const Index* ids = indices + 5 * sampleIndex;
  const Point* vertices = mesh + frame * vertexCount;
  Point scleraLeft = vertices[ids[0]], scleraRight = vertices[ids[1]],
        center = (scleraLeft + scleraRight) * .5f;
  Point limbus = vertices[ids[2]] - center, apex = vertices[ids[3]] - center,
        sample = vertices[ids[4]] - center;
  float radius = .5f * norm(scleraLeft - scleraRight);
  Point apexDirection = unit(apex), sampleDirection = unit(sample),
        limbusDirection = unit(limbus);
  float blend = 0, sampleSlope = 0, limbusSlope = 0;
  Point apexGradient = {}, limbusGradient = {},
        sampleGradient = sampleDirection * (-1.f);
  if (dot(sampleDirection, apexDirection) >
      dot(limbusDirection, apexDirection)) {
    float limbusAngle = angle(limbusDirection, apexDirection),
          sampleAngle = angle(sampleDirection, apexDirection);
    if (limbusAngle > 0) {
      float angularScale = 3.141592653589793f / limbusAngle;
      blend = (1.f + cosf(sampleAngle * angularScale)) * .5f;
      sampleSlope = -.5f * angularScale * sinf(sampleAngle * angularScale) *
                    (norm(apex) - radius);
      limbusSlope = -sampleSlope * sampleAngle / limbusAngle;
      if (gradients) {
        apexGradient =
            apexDirection * blend +
            (angleGradientFirst(apexDirection, sampleDirection, sampleAngle) *
                 sampleSlope +
             angleGradientFirst(apexDirection, limbusDirection, limbusAngle) *
                 limbusSlope) /
                norm(apex);
        limbusGradient =
            angleGradientFirst(limbusDirection, apexDirection, limbusAngle) *
            (limbusSlope / norm(limbus));
        sampleGradient =
            sampleGradient +
            angleGradientFirst(sampleDirection, apexDirection, sampleAngle) *
                (sampleSlope / norm(sample));
      }
    }
  }
  float gap = offset + radius + blend * (norm(apex) - radius) - norm(sample);
  int row = frame * sampleCount + sampleIndex;
  residual[row] = penetrationOnly ? fmaxf(gap, 0.f) : gap;
  if (!gradients) return;
  Point radiusGradient = unit(scleraLeft - scleraRight) * (.5f * (1.f - blend));
  Point centerGradient =
      (apexGradient + limbusGradient + sampleGradient) * (-.5f);
  Point partials[5] = {centerGradient + radiusGradient,
                       centerGradient - radiusGradient, limbusGradient,
                       apexGradient, sampleGradient};
  for (int k = 0; k < 5; k++)
    gradients[row * 5 + k] =
        (penetrationOnly && gap <= 0) ? make_float3(0, 0, 0) : partials[k];
}
API eye_contact(cudaStream_t stream, int frameCount, int vertexCount,
                int sampleCount, const Point* v, const Index* ids, float off,
                int penetrationOnly, float* residual, Point* gradients) {
  eyes<<<dim3((sampleCount + 127) / 128, frameCount), 128, 0, stream>>>(
      vertexCount, sampleCount, v, ids, off, penetrationOnly, residual,
      gradients);
  return cudaGetLastError();
}

// Each warp searches the 5 by 95 possible correspondences at one lip column.
// The backpropagation stencil touches only the one-ring of its matched
// endpoint.
__device__ void corner(const Point* v, const Index* triangles, int t, int* ids,
                       Point& e, Point& f, Point& face, float& theta) {
  int k = t % 3;
  for (int j = 0; j < 3; j++) ids[j] = triangles[(t / 3) * 3 + (k + j) % 3];
  e = v[ids[1]] - v[ids[0]];
  f = v[ids[2]] - v[ids[0]];
  face = unit(cross3(e, f));
  theta = 2.f * asinf(fminf(1.f - 1e-7f, .5f * norm(unit(e) - unit(f))));
}
__global__ void lips(int vertexCount, int maxDegree, const Point* vertices,
                     const Index* lip, const Index* triangles,
                     const Index* ring, float* residual, Index* indices,
                     Point* gradients) {
  int column = blockIdx.x, frame = blockIdx.y, lane = threadIdx.x;
  const Point* positions = vertices + frame * vertexCount;
  const Index* sourceLip = lip + kVerticesPerLip * (column / kLipColumns);
  const Index* oppositeLip = lip + kVerticesPerLip * (1 - column / kLipColumns);
  float bestSquaredDistance = 1e18f;
  int closestPair = 0;
  for (int i = lane; i < kPairCount; i += 32) {
    Point d = positions[sourceLip[kLipColumns * (i / kVerticesPerLip) +
                                  column % kLipColumns]] -
              positions[oppositeLip[i % kVerticesPerLip]];
    float squaredDistance = dot(d, d);
    if (squaredDistance < bestSquaredDistance) {
      closestPair = i;
      bestSquaredDistance = squaredDistance;
    }
  }
  for (int k = 16; k; k /= 2) {
    float val = __shfl_down_sync(0xffffffff, bestSquaredDistance, k);
    int id = __shfl_down_sync(0xffffffff, closestPair, k);
    if (val < bestSquaredDistance ||
        (val == bestSquaredDistance && id < closestPair)) {
      closestPair = id;
      bestSquaredDistance = val;
    }
  }
  closestPair = __shfl_sync(0xffffffff, closestPair, 0);
  int sourceIndex = sourceLip[kLipColumns * (closestPair / kVerticesPerLip) +
                              column % kLipColumns],
      targetIndex = oppositeLip[closestPair % kVerticesPerLip];
  Point delta = positions[sourceIndex] - positions[targetIndex];
  int row = frame * kLipResiduals + column;
  int ids[3] = {0, 0, 0};
  int cornerIndex =
      (lane < maxDegree) ? ring[targetIndex * maxDegree + lane] : -1;
  Point firstEdge = {}, secondEdge = {}, faceNormal = {};
  float cornerAngle = 0;
  if (cornerIndex >= 0)
    corner(positions, triangles, cornerIndex, ids, firstEdge, secondEdge,
           faceNormal, cornerAngle);
  Point normalSum = faceNormal * cornerAngle;
  for (int k = 16; k; k /= 2) {
    normalSum.x += __shfl_xor_sync(0xffffffff, normalSum.x, k);
    normalSum.y += __shfl_xor_sync(0xffffffff, normalSum.y, k);
    normalSum.z += __shfl_xor_sync(0xffffffff, normalSum.z, k);
  }
  Point normal =
      norm(normalSum) > 1e-12f ? unit(normalSum) : make_float3(1, 0, 0);
  float d = dot(delta, normal);
  float phase = fminf(1.f, fmaxf(0.f, d / kLipGapMeters)) * kHalfPi;
  if (lane == 0) residual[row] = kSqrtTwo * sinf(phase);
  if (!gradients) return;
  float slope = d >= 0 && d <= kLipGapMeters ? kLipSlope * cosf(phase) : 0;
  int rowStart = row * (2 + maxDegree * 3);
  if (lane == 0) {
    indices[rowStart] = sourceIndex;
    indices[rowStart + 1] = targetIndex;
    gradients[rowStart] = normal * slope;
    gradients[rowStart + 1] = normal * (-slope);
  }
  if (lane >= maxDegree) return;
  Point firstEdgeGradient = {}, secondEdgeGradient = {};
  if (cornerIndex >= 0 && slope != 0 && norm(normalSum) > 1e-12f) {
    Point adjoint = unitVectorAdjoint(normalSum, delta);
    Point normalGradient =
        unitVectorAdjoint(cross3(firstEdge, secondEdge), adjoint * cornerAngle);
    Point chord = unit(firstEdge) - unit(secondEdge);
    float halfChord = norm(chord) * .5f;
    Point angleGradient = halfChord < 1.f - 1e-7f
                              ? unit(chord) * (dot(adjoint, faceNormal) /
                                               sqrtf(1 - halfChord * halfChord))
                              : make_float3(0, 0, 0);
    firstEdgeGradient = cross3(secondEdge, normalGradient) +
                        unitVectorAdjoint(firstEdge, angleGradient);
    secondEdgeGradient = cross3(normalGradient, firstEdge) -
                         unitVectorAdjoint(secondEdge, angleGradient);
  }
  rowStart += 2 + 3 * lane;
  for (int j = 0; j < 3; j++) indices[rowStart + j] = ids[j];
  gradients[rowStart] = (firstEdgeGradient + secondEdgeGradient) * (-slope);
  gradients[rowStart + 1] = firstEdgeGradient * slope;
  gradients[rowStart + 2] = secondEdgeGradient * slope;
}
API lip_contact(cudaStream_t stream, int frameCount, int vertexCount,
                int maxDegree, const Point* v, const Index* lip,
                const Index* triangles, const Index* ring, float* residual,
                Index* indices, Point* gradients) {
  if (maxDegree > 32) return cudaErrorInvalidValue;
  lips<<<dim3(kLipResiduals, frameCount), 32, 0, stream>>>(
      vertexCount, maxDegree, v, lip, triangles, ring, residual, indices,
      gradients);
  return cudaGetLastError();
}

// One CUDA block per deformed support plane; the second pass evaluates every
// query. Keep the bitwise-active set for the derivative (both maxima can have
// ties).
__device__ __forceinline__ void makeHullPlane(int vertexCount, int planeCount,
                                              int supportCount,
                                              const Point* positionsByFrame,
                                              const Index* triangles,
                                              const Index* vertices,
                                              Point* normals, float* signs,
                                              float* support, float* offsets) {
  const Point* positions = positionsByFrame + blockIdx.y * vertexCount;
  int plane = blockIdx.x;
  int i = blockIdx.y * planeCount + plane;
  Point a = positions[triangles[plane * 3]],
        e = positions[triangles[plane * 3 + 1]] - a,
        w = positions[triangles[plane * 3 + 2]] - a;
  const float epsilon = 1.1920928955078125e-7f;
  Point crossProduct = cross3(unit(e, epsilon), unit(w, epsilon));
  bool degenerate =
      norm(e) <= epsilon || norm(w) <= epsilon || norm(crossProduct) <= epsilon;
  Point normal = unit(crossProduct, epsilon);
  int lane = threadIdx.x;
  Point centroidSum = {};
  for (int j = lane; j < supportCount; j += 32)
    centroidSum = centroidSum + positions[vertices[j]];
  for (int k = 16; k; k /= 2) {
    centroidSum.x += __shfl_xor_sync(0xffffffff, centroidSum.x, k);
    centroidSum.y += __shfl_xor_sync(0xffffffff, centroidSum.y, k);
    centroidSum.z += __shfl_xor_sync(0xffffffff, centroidSum.z, k);
  }
  float sign =
      dot(normal, a - centroidSum / float(supportCount)) < 0 ? -1.f : 1.f;
  normal = normal * sign;
  float largest = -1e20f;
  for (int j = lane; j < supportCount; j += 32) {
    float val = dot(normal, positions[vertices[j]]);
    support[i * supportCount + j] = val;
    largest = fmaxf(largest, val);
  }
  for (int k = 16; k; k /= 2)
    largest = fmaxf(largest, __shfl_xor_sync(0xffffffff, largest, k));
  if (!lane) {
    normals[i] = normal;
    signs[i] = sign;
    offsets[i] = degenerate ? 1.e9f : largest;
  }
}
__global__ void planes(int vertexCount, int planeCount, int supportCount,
                       const Point* positionsByFrame, const Index* triangles,
                       const Index* vertices, Point* normals, float* signs,
                       float* support, float* offsets) {
  makeHullPlane(vertexCount, planeCount, supportCount, positionsByFrame,
                triangles, vertices, normals, signs, support, offsets);
}
__device__ __forceinline__ void testHullQuery(
    int vertexCount, int planeCount, int queryCount, float pad,
    const Point* positionsByFrame, const Index* queries, const Point* normals,
    const float* offsets, float* planes, float* dist, float* res) {
  int frame = blockIdx.y, i = blockIdx.x, row = frame * queryCount + i;
  Point sample = positionsByFrame[frame * vertexCount + queries[i]];
  float maxDistance = -1.e9f;
  for (int j = threadIdx.x; j < planeCount; j += 32) {
    int k = frame * planeCount + j;
    float val = dot(normals[k], sample) - offsets[k];
    planes[row * planeCount + j] = val;
    maxDistance = fmaxf(maxDistance, val);
  }
  for (int k = 16; k; k /= 2)
    maxDistance =
        fmaxf(maxDistance, __shfl_xor_sync(0xffffffff, maxDistance, k));
  if (!threadIdx.x) {
    dist[row] = maxDistance;
    res[row] = fminf((maxDistance <= -1e8f ? 0.f : maxDistance) - pad, 0.f);
  }
}
__global__ void queries(int vertexCount, int planeCount, int queryCount,
                        float pad, const Point* positionsByFrame,
                        const Index* queries, const Point* normals,
                        const float* offsets, float* planes, float* dist,
                        float* res) {
  testHullQuery(vertexCount, planeCount, queryCount, pad, positionsByFrame,
                queries, normals, offsets, planes, dist, res);
}
API hull_contact(cudaStream_t stream, int frameCount, int vertexCount,
                 int planeCount, int supportCount, int queryCount, float pad,
                 const Point* v, const Index* triangles, const Index* vertices,
                 const Index* q, Point* normal, float* signs, float* support,
                 float* offsets, float* all, float* dist, float* res) {
  planes<<<dim3(planeCount, frameCount), 32, 0, stream>>>(
      vertexCount, planeCount, supportCount, v, triangles, vertices, normal,
      signs, support, offsets);
  queries<<<dim3(queryCount, frameCount), 32, 0, stream>>>(
      vertexCount, planeCount, queryCount, pad, v, q, normal, offsets, all,
      dist, res);
  return cudaGetLastError();
}

__global__ void groupedPlanes(const __grid_constant__ HullBatch batch) {
  const auto& h = batch.groups[blockIdx.z];
  if (blockIdx.x >= h.planeCount) return;
  makeHullPlane(h.vertexCount, h.planeCount, h.supportCount,
                reinterpret_cast<const Point*>(h.positions), h.triangles,
                h.vertices, reinterpret_cast<Point*>(h.normals), h.signs,
                h.supports, h.offsets);
}

__global__ void groupedQueries(const __grid_constant__ HullBatch batch) {
  const auto& h = batch.groups[blockIdx.z];
  if (blockIdx.x >= h.queryCount) return;
  testHullQuery(h.vertexCount, h.planeCount, h.queryCount, h.pad,
                reinterpret_cast<const Point*>(h.positions), h.query,
                reinterpret_cast<const Point*>(h.normals), h.offsets,
                h.distances, h.maximum, h.residual);
}

API grouped_contacts(cudaStream_t stream, const HullBatch* batch, int maxPlanes,
                     int maxQueries) {
  groupedPlanes<<<dim3(maxPlanes, 1, kHullGroups), 32, 0, stream>>>(*batch);
  groupedQueries<<<dim3(maxQueries, 1, kHullGroups), 32, 0, stream>>>(*batch);
  return cudaGetLastError();
}
