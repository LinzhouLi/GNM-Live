#pragma once
#include <stdint.h>

// An online iteration has five skin queries (teeth and tongue) and two
// inner-wall queries (tongue tip and middle). All seven share launch geometry
// but have distinct plane counts, index spaces and Jacobian widths.
// The CUDA launch copies the descriptors by value, including in captured
// graphs. Keep this layout in sync with runtime.hulls._Hull.
constexpr int kHullGroups = 7;
struct HullGroup {
  int vertexCount, columnCount, planeCount, supportCount, queryCount;
  float pad;
  const float *positions, *vertexJacobian;
  const int64_t *triangles, *vertices, *query;
  float *normals, *signs, *supports, *offsets;
  float *distances, *maximum, *residual, *jacobian;
};
static_assert(sizeof(HullGroup) == 128, "Unexpected descriptor packing");
struct HullBatch {
  HullGroup groups[kHullGroups];
};
