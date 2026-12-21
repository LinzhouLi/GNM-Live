#include "export.cuh"
// Deterministic nearest triangle ID, perspective-correct smooth normals and
// the same GNM skin texture and wrapped lighting as the WebGL viewer.
#include <cuda_runtime.h>
#include <stdint.h>
using DepthAndTriangle = unsigned long long;
__device__ float3 sub(float3 a, float3 b) {
  return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__device__ float3 times(float3 a, float u) {
  return make_float3(a.x * u, a.y * u, a.z * u);
}
__device__ float3 unit(float3 a) {
  return times(a, rsqrtf(fmaxf(1.e-22f, a.x * a.x + a.y * a.y + a.z * a.z)));
}
__device__ float3 cross3(float3 a, float3 b) {
  return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
                     a.x * b.y - a.y * b.x);
}
__device__ float3 proj(float3 p, float4 k) {
  return make_float3(p.x / p.z * k.x + k.z, p.y / p.z * k.y + k.w, 1 / p.z);
}
__device__ float edge(float3 a, float3 b, float x, float y) {
  return (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
}
__global__ void raster(int vertexCount, int faceCount, int width, int height,
                       const int3* triangles, const float3* positions,
                       const float4* intrinsics, float3* vertexNormals,
                       DepthAndTriangle* image) {
  int b = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= faceCount) return;
  int3 tri = triangles[i];
  int indices[3] = {tri.x, tri.y, tri.z};
  float3 p[3];
  for (int k = 0; k < 3; k++) p[k] = positions[vertexCount * b + indices[k]];
  // Masked frames and geometry behind the near plane must not be rasterized.
  if (!(p[0].z > 0 && p[1].z > 0 && p[2].z > 0)) return;
  float3 n = cross3(sub(p[1], p[0]), sub(p[2], p[0]));
  for (int k = 0; k < 3; k++) {
    float3* v = vertexNormals + b * vertexCount + indices[k];
    atomicAdd(&v->x, n.x);
    atomicAdd(&v->y, n.y);
    atomicAdd(&v->z, n.z);
  }
  float3 a = proj(p[0], intrinsics[b]), c = proj(p[1], intrinsics[b]),
         d = proj(p[2], intrinsics[b]);
  float signedArea = edge(a, c, d.x, d.y);
  if (signedArea >= -1e-7f) return;  // Back faces in the +Y down camera.
  int x0 = max(0, int(floorf(fminf(a.x, fminf(c.x, d.x))))),
      x1 = min(width - 1, int(ceilf(fmaxf(a.x, fmaxf(c.x, d.x)))));
  int y0 = max(0, int(floorf(fminf(a.y, fminf(c.y, d.y))))),
      y1 = min(height - 1, int(ceilf(fmaxf(a.y, fmaxf(c.y, d.y)))));
  for (int y = y0; y <= y1; y++)
    for (int x = x0; x <= x1; x++) {
      float w0 = edge(c, d, x + .5f, y + .5f) / signedArea,
            w1 = edge(d, a, x + .5f, y + .5f) / signedArea, w2 = 1.f - w0 - w1;
      if (fminf(w0, fminf(w1, w2)) >= -1.e-5f) {
        unsigned int z =
            __float_as_uint(1.f / (a.z * w0 + c.z * w1 + d.z * w2));
        atomicMin(&image[(b * height + y) * width + x],
                  (DepthAndTriangle(z) << 32) | DepthAndTriangle(i));
      }
    }
}
// The 4096-square skin texture is followed by its successive half-size mipmaps.
__device__ float texel(const unsigned char* levels, float u, float v, int level) {
  int size = 4096 >> level;
  const auto* data = levels + (4096 * 4096 - size * size) * 4 / 3;
  float x = __saturatef(u) * size - .5f;
  float y = __saturatef(1.f - v) * size - .5f;
  int ix = int(floorf(x)), iy = int(floorf(y));
  float fx = x - ix, fy = y - iy;
  int mask = size - 1;
  int x0 = ix & mask, x1 = (ix + 1) & mask;
  int y0 = (iy & mask) * size, y1 = ((iy + 1) & mask) * size;
  float a = (1 - fx) * data[y0 + x0] + fx * data[y0 + x1];
  float b = (1 - fx) * data[y1 + x0] + fx * data[y1 + x1];
  return ((1 - fy) * a + fy * b) / 255.f;
}

__device__ float dot3(float3 a, float3 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ unsigned char linear_rgb(float value) {
  return __float2uint_rn(255.f * __saturatef(value));
}

__global__ void shade(int vertexCount, int width, int height,
                      const int3* triangles, const float3* positions,
                      const float4* intrinsics, const float3* vertexNormals,
                      const DepthAndTriangle* image, uchar3* rgb, const float2* uv,
                      const uchar3* colors, const unsigned char* levels) {
  int b = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= width * height) return;
  int idx = i + width * height * b;
  if (image[idx] == ~0ull) return;
  int face = int(image[idx] & 0xffffffffull);
  int3 t = triangles[face];
  int ids[3] = {t.x, t.y, t.z};
  float4 camera = intrinsics[b];
  float3 p[3];
  for (int k = 0; k < 3; k++)
    p[k] = proj(positions[vertexCount * b + ids[k]], camera);
  float x = i % width + .5f, y = i / width + .5f;
  float3 norm{}, base{};
  float sum = 0, u = 0, v = 0;
  float2 dx{}, dy{};
  uv += 3 * face;
  for (int k = 0; k < 3; k++) {
    float3 a = p[(k + 1) % 3], c = p[(k + 2) % 3];
    // Negative screen area after culling. Common scale cancels on normalization.
    float w = -edge(a, c, x, y) * p[k].z;
    float3 n = times(unit(vertexNormals[b * vertexCount + ids[k]]), w);
    norm.x += n.x;
    norm.y += n.y;
    norm.z += n.z;
    uchar3 color = colors[ids[k]];
    base.x += color.x * w;
    base.y += color.y * w;
    base.z += color.z * w;
    u += uv[k].x * w;
    v += uv[k].y * w;
    sum += w;
  }
  norm = unit(norm);
  base = times(base, 1.f / (255.f * sum));
  float albedo = 1.f;
  if (uv[0].x >= 0) {
    u /= sum;
    v /= sum;
    // Perspective-correct screen derivatives for mip level selection.
    for (int k = 0; k < 3; k++) {
      float3 a = p[(k + 1) % 3], c = p[(k + 2) % 3];
      float du = (uv[k].x - u) * p[k].z, dv = (uv[k].y - v) * p[k].z;
      dx.x += (c.y - a.y) * du;
      dx.y += (c.y - a.y) * dv;
      dy.x += (a.x - c.x) * du;
      dy.y += (a.x - c.x) * dv;
    }
    float footprint = fmaxf(hypotf(dx.x, dx.y), hypotf(dy.x, dy.y)) * 4096.f / sum;
    float lod = fminf(12.f, log2f(fmaxf(1.f, footprint)));
    int level = int(lod);
    float a = texel(levels, u, v, level);
    float c = texel(levels, u, v, min(12, level + 1));
    albedo = .5f + .5f * (a + (lod - level) * (c - a));
  }
  float3 view = unit(make_float3((camera.z - x) / camera.x, (camera.w - y) / camera.y, -1));
  float3 light = unit(make_float3(1, -1, -1));
  float nv = dot3(norm, view);
  float nl = __saturatef(((nv < 0 ? -1.f : 1.f) * dot3(norm, light) + .8f) / 1.8f);
  float vh = sqrtf(__saturatef(.5f + .5f * dot3(view, light)));
  float fresnel = .04f + .96f * powf(1.f - vh, 5.f);
  nv = fmaxf(.001f, fabsf(nv));
  float visibility = 4 * nl * nv / ((1 + nl) * (1 + nv));
  float spec = fresnel * visibility / (4 * nl * nv + .001f);
  float gain = (3.34f / 3.14159265f) * nl;
  float3 shaded = times(base, ((1 - fresnel) * .96f * albedo + spec) * gain);
  rgb[idx] = make_uchar3(linear_rgb(shaded.x), linear_rgb(shaded.y), linear_rgb(shaded.z));
}

GNM_EXPORT int mesh_textured(cudaStream_t stream, int frameCount, int vertexCount,
                             int faceCount, int width, int height, const int3* t,
                             const float3* v, const float4* intrinsics, float3* n,
                             DepthAndTriangle* z, uchar3* rgb, const float2* uv,
                             const uchar3* colors, const unsigned char* levels) {
  raster<<<dim3((faceCount + 127) / 128, frameCount), 128, 0, stream>>>(
      vertexCount, faceCount, width, height, t, v, intrinsics, n, z);
  shade<<<dim3((width * height + 255) / 256, frameCount), 256, 0, stream>>>(
      vertexCount, width, height, t, v, intrinsics, n, z, rgb, uv, colors, levels);
  return cudaGetLastError();
}
