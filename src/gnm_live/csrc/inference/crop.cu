#include "export.cuh"
// Pixel-centred sampling for GLR-Large and GMR. One thread per output pixel.
// Input BGR uint8 comes from the decoder; the ViT takes RGB uint8 NHWC.
// OpenCV's affine path uses 10 fixed-point bits before a 5-bit filter lookup.
#include <cuda_runtime.h>

#include <cstdint>

namespace {
constexpr int kGlrSide = 448, kGmrSide = 252;
constexpr int kTable = 32;
constexpr int kAffine = 1024;
constexpr int kRound = kAffine / kTable / 2;

struct Image {
    const uchar3 *data;
    int width;
    int height;

    __device__ float3 pixel(int x, int y) const {
        if (unsigned(x) >= unsigned(width) || unsigned(y) >= unsigned(height))
            return {0.f, 0.f, 0.f};
        uchar3 p = data[y * width + x];
        return {float(p.x), float(p.y), float(p.z)};
    }

    // OpenCV prescales boxes wider than two output images with INTER_AREA.
    // This branch only executes on large faces in higher resolution streams.
    __device__ float3 area(int x, int y, float scale) const {
        if (scale >= 1.f) return pixel(x, y);
        if (unsigned(x) >= unsigned(__float2int_rn(width * scale)) ||
            unsigned(y) >= unsigned(__float2int_rn(height * scale)))
            return {0.f, 0.f, 0.f};
        const float x0 = x / scale, y0 = y / scale;
        const float x1 = fminf((x + 1.f) / scale, width);
        const float y1 = fminf((y + 1.f) / scale, height);
        float3 sum = {};
        for (int r = int(y0); r < y1; ++r) {
            const float dy = fminf(r + 1.f, y1) - fmaxf(float(r), y0);
            for (int c = int(x0); c < x1; ++c) {
                float weight = dy * (fminf(c + 1.f, x1) - fmaxf(float(c), x0));
                float3 value = pixel(c, r);
                sum.x += weight * value.x;
                sum.y += weight * value.y;
                sum.z += weight * value.z;
            }
        }
        float inv = 1.f / ((x1 - x0) * (y1 - y0));
        return {nearbyintf(sum.x * inv), nearbyintf(sum.y * inv), nearbyintf(sum.z * inv)};
    }
};

__device__ uint8_t blend(int wx, int wy, int a, int b, int c, int d) {
    const int top = a * (32 - wx) + b * wx;
    const int bottom = c * (32 - wx) + d * wx;
    return uint8_t((top * (32 - wy) + bottom * wy + 512) >> 10);
}

// GLR and GMR both use RGB zero outside the image. Image::area handles
// each bilinear tap, including after the optional area downsample.
template <int kSide>
__global__ void cropKernel(Image image, const float *roi, uchar3 *rgb) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= kSide || y >= kSide) return;
    // Match cv::warpAffine's double precision inversion of a float32 scale/shift.
    const float s = roi[2];
    const float pre = fminf(2.f * s, 1.f);
    const double inverse = double(pre) / double(s);
    const double tx = double(roi[0] * s) * inverse;
    const double ty = double(roi[1] * s) * inverse;
    const int fx =
        (__double2int_rn(tx * kAffine) + __double2int_rn(x * inverse * kAffine) + kRound) >> 5;
    const int fy = (__double2int_rn((y * inverse + ty) * kAffine) + kRound) >> 5;
    const int u = fx >> 5, v = fy >> 5;
    const int wx = fx & 31, wy = fy & 31;
    float3 a = image.area(u, v, pre);
    float3 b = image.area(u + 1, v, pre);
    float3 c = image.area(u, v + 1, pre);
    float3 d = image.area(u + 1, v + 1, pre);
    rgb[y * kSide + x] = {blend(wx, wy, a.z, b.z, c.z, d.z), blend(wx, wy, a.y, b.y, c.y, d.y),
                          blend(wx, wy, a.x, b.x, c.x, d.x)};
}
}  // namespace

GNM_EXPORT int crop(cudaStream_t stream, const uchar3 *bgr, int width,
                                          int height, const float *roi, uchar3 *rgb) {
    cropKernel<kGlrSide><<<dim3(14, 56), dim3(32, 8), 0, stream>>>(
        {bgr, width, height}, roi, rgb);
    return cudaGetLastError();
}

GNM_EXPORT int crop_gmr(cudaStream_t stream, const uchar3 *bgr, int width,
                                              int height, const float *roi, uchar3 *rgb) {
    const dim3 grid((kGmrSide + 31) / 32, (kGmrSide + 7) / 8);
    cropKernel<kGmrSide><<<grid, dim3(32, 8), 0, stream>>>(
        {bgr, width, height}, roi, rgb);
    return cudaGetLastError();
}
