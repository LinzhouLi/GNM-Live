#include "export.cuh"
// Single-image noncausal attention for the GNM 16 x 64 ViT heads.
// An SM80+ CTA handles 16 queries per warp. All keys are visited, including
// both global tokens. fp16 matrix inputs, float softmax, float accumulators.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {
using U = unsigned int;
using H = __half;
constexpr int kHead = 64, kHeads = 16;
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ U shared(const void* p) {
    return static_cast<U>(__cvta_generic_to_shared(p));
}
// Row-dependent XOR keeps an 8x8 fragment on distinct shared-memory banks.
__device__ __forceinline__ int tile(int row, int column) {
    return row * kHead + ((column ^ (row & 7)) * 8);
}
__device__ __forceinline__ void copy16(H* dst, const H* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(shared(dst)), "l"(src),
                 "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void load_q(U* v, const H* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
                 : "r"(shared(p)));
}
template <bool Transpose>
__device__ __forceinline__ void load_b(U* v, const H* p) {
    if constexpr (Transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                     : "=r"(v[0]), "=r"(v[1])
                     : "r"(shared(p)));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(v[0]), "=r"(v[1])
                     : "r"(shared(p)));
    }
}
__device__ __forceinline__ void mma(float* acc, const U* a, const U* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ U half_pair(float x, float y) {
    U out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(x), "f"(y));
    return out;
}

template <int Warps, int N>
__device__ __forceinline__ void stage(H* sm, const H* base, int stride, int valid) {
    constexpr int threads = Warps * 32;
#pragma unroll
    for (int i = 0; i < N * 8; i += threads) {
        int id = threadIdx.x + i;
        const int row = id >> 3;
        const int col = id & 7;
        if (id < N * 8) copy16(sm + tile(row, col), base + row * stride + col * 8, row < valid);
    }
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int Warps, int N>
__global__ void attend(const H* __restrict__ q, const H* __restrict__ k, const H* __restrict__ v,
                       H* __restrict__ output, int queries, int keys, int qrow, int qhead,
                       int kvrow, int kvhead) {
    constexpr int M = Warps * 16;
    constexpr int T = N * 64;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int block_start = blockIdx.x * M;
    const int query = block_start + warp * 16;
    const int h = blockIdx.y;
    q += h * qhead;
    k += h * kvhead;
    v += h * kvhead;
    output += h * kHead;
    __shared__ __align__(128) H sm[4 * T];
    H* scratch = sm + 2 * T;
    stage<Warps, M>(scratch, q + block_start * qrow, qrow, queries - block_start);
    stage<Warps, N>(sm, k, kvrow, keys);
    stage<Warps, N>(sm + T, v, kvrow, keys);
    asm volatile("cp.async.wait_group 2;\n" ::);
    __syncthreads();
    U query_frag[4][4];
#pragma unroll
    for (int d = 0; d < 4; ++d)
        load_q(query_frag[d], scratch + tile(16 * warp + (lane & 15), d * 2 + (lane >> 4)));
    __syncthreads();
    float out[8][4] = {};
    float maximum[2] = {-1.e30f, -1.e30f}, total[2] = {};
    int buffer = 0;
    for (int offset = 0; offset < keys; offset += N) {
        H *key = sm + buffer * T, *val = key + T;
        buffer ^= 2;
        H* next = sm + buffer * T;
        const bool more = offset + N < keys;
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        if (more) stage<Warps, N>(next, k + (offset + N) * kvrow, kvrow, keys - offset - N);
        float s[N / 8][4] = {};
#pragma unroll
        for (int d = 0; d < 4; d++) {
#pragma unroll
            for (int n = 0; n < N / 8; n++) {
                U b[2];
                load_b<false>(b, key + tile(n * 8 + (lane & 7), d * 2 + ((lane >> 3) & 1)));
                mma(s[n], query_frag[d], b);
            }
        }
        if (more) {
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        if (more) stage<Warps, N>(next + T, v + (offset + N) * kvrow, kvrow, keys - offset - N);
        if (!more) {
#pragma unroll
            for (int n = 0; n < N / 8; n++) {
                int col = offset + n * 8 + 2 * (lane & 3);
                if (col >= keys) s[n][0] = s[n][2] = -1.e30f;
                if (col + 1 >= keys) s[n][1] = s[n][3] = -1.e30f;
            }
        }
#pragma unroll
        for (int r = 0; r < 2; r++) {
            float high = maximum[r];
#pragma unroll
            for (int n = 0; n < N / 8; n++) high = fmaxf(high, fmaxf(s[n][2 * r], s[n][2 * r + 1]));
            high = fmaxf(high, __shfl_xor_sync(0xffffffff, high, 1));
            high = fmaxf(high, __shfl_xor_sync(0xffffffff, high, 2));
            float rescale = exp2f((maximum[r] - high) * kLog2e);
            maximum[r] = high;
            float sum = 0;
#pragma unroll
            for (int n = 0; n < N / 8; n++) {
#pragma unroll
                for (int col = 0; col < 2; col++) {
                    float prob = exp2f((s[n][r * 2 + col] - high) * kLog2e);
                    s[n][r * 2 + col] = prob;
                    sum += prob;
                }
            }
            total[r] = total[r] * rescale + sum;
#pragma unroll
            for (int col = 0; col < 8; col++) {
                out[col][r * 2] *= rescale;
                out[col][r * 2 + 1] *= rescale;
            }
        }
#pragma unroll
        for (int n = 0; n < N / 16; n++) {
            U a[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                auto pair = s[n * 2 + i / 2] + (i % 2) * 2;
                a[i] = half_pair(pair[0], pair[1]);
            }
#pragma unroll
            for (int d = 0; d < 8; d++) {
                U b[2];
                load_b<true>(b, val + tile(16 * n + (lane & 15), d));
                mma(out[d], a, b);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
        int row = query + lane / 4 + r * 8;
        float sum = total[r];
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        const float inverse = 1.f / sum;
        if (row < queries) {
#pragma unroll
            for (int d = 0; d < 8; d++)
                *reinterpret_cast<U*>(output + row * kHead * kHeads + 8 * d + (lane & 3) * 2) =
                    half_pair(out[d][r * 2] * inverse, out[d][r * 2 + 1] * inverse);
        }
    }
}
template <int W, int N>
void run(cudaStream_t stream, const H* q, const H* k, const H* v, H* out, int m, int n, int qs,
         int qh, int ks, int kh) {
    attend<W, N><<<dim3((m + 16 * W - 1) / (16 * W), 16), W * 32, 0, stream>>>(q, k, v, out, m, n,
                                                                               qs, qh, ks, kh);
}
}  // namespace

GNM_EXPORT int self_attention(cudaStream_t stream, const H* q, const H* k,
                                                    const H* v, H* out, int m, int n, int qs,
                                                    int qh, int ks, int kh, int mode) {
    if (mode == 32)
        run<4, 32>(stream, q, k, v, out, m, n, qs, qh, ks, kh);
    else if (mode == 64)
        run<4, 64>(stream, q, k, v, out, m, n, qs, qh, ks, kh);
    else
        return cudaErrorInvalidValue;
    return cudaGetLastError();
}
