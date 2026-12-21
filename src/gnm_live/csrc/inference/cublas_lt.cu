#include "export.cuh"
// cuBLASLt inference plans for the ViT. All linear layers are evaluated;
// epilogues may fuse bias + GELU or bias + the residual connection.
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <memory>
#include <vector>

#define API GNM_EXPORT int
#define BLAS(call)                                       \
    do {                                                 \
        auto rc = (call);                                \
        if (rc != CUBLAS_STATUS_SUCCESS) return int(rc); \
    } while (0)
#define CUDA(call)                                    \
    do {                                              \
        auto rc = (call);                             \
        if (rc != cudaSuccess) return 1000 + int(rc); \
    } while (0)

namespace {
constexpr int kCandidates = 48;

struct Timer {
    cudaEvent_t start = nullptr, stop = nullptr;
    ~Timer() {
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
    }
};

struct Plan {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t matmul = nullptr;
    cublasLtMatmulPreference_t preference = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulHeuristicResult_t options[kCandidates]{};
    int count = 0;
    float beta = 0.f;
    size_t bytes = 0;
    void *workspace = nullptr;
    bool biased = true;
    bool half_math = false;
    ~Plan() {
        if (matmul) cublasLtMatmulDescDestroy(matmul);
        if (preference) cublasLtMatmulPreferenceDestroy(preference);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (c) cublasLtMatrixLayoutDestroy(c);
    }
    int run(cudaStream_t stream, int index, const void *weight, const void *input, const void *bias,
            const void *residual, void *output) {
        if (index < 0 || index >= count || bool(bias) != biased || bool(residual) != (beta != 0.f))
            return -1;
        if (bias)
            BLAS(cublasLtMatmulDescSetAttribute(matmul, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias,
                                                sizeof(bias)));
        const float alpha = 1.f;
        const __half a16 = __float2half(alpha), b16 = __float2half(beta);
        const void *ap = half_math ? (const void *)&a16 : (const void *)&alpha;
        const void *bp = half_math ? (const void *)&b16 : (const void *)&beta;
        BLAS(cublasLtMatmul(handle, matmul, ap, weight, a, input, b, bp,
                            residual ? residual : output, c, output, c, &options[index].algo,
                            workspace, bytes, stream));
        return 0;
    }
};
}  // namespace

API create_handle(cublasLtHandle_t *handle) { return int(cublasLtCreate(handle)); }
API destroy_handle(cublasLtHandle_t handle) { return int(cublasLtDestroy(handle)); }
API lt_version() { return int(cublasLtGetVersion()); }

API make_plan(cublasLtHandle_t handle, int tokens, int input_dim, int output_dim, int biased,
              int gelu, int skip, int half_math, void *workspace, size_t bytes, Plan **result,
              int *count) {
    auto plan = std::make_unique<Plan>();
    plan->handle = handle;
    plan->bytes = bytes;
    plan->half_math = half_math != 0;
    plan->workspace = workspace;
    plan->beta = skip ? 1.f : 0.f;
    plan->biased = biased != 0;
    // Torch stores [tokens, K] and [N,K] in row-major order. Compute
    // [N,tokens] column-major as transpose(W) @ X, without a copy.
    BLAS(cublasLtMatmulDescCreate(&plan->matmul,
                                  half_math ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F,
                                  half_math ? CUDA_R_16F : CUDA_R_32F));
    const cublasOperation_t trans = CUBLAS_OP_T;
    BLAS(cublasLtMatmulDescSetAttribute(plan->matmul, CUBLASLT_MATMUL_DESC_TRANSA, &trans,
                                        sizeof(trans)));
    const cublasLtEpilogue_t op =
        gelu ? CUBLASLT_EPILOGUE_GELU_BIAS
             : (biased ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT);
    BLAS(cublasLtMatmulDescSetAttribute(plan->matmul, CUBLASLT_MATMUL_DESC_EPILOGUE, &op,
                                        sizeof(op)));
    BLAS(cublasLtMatrixLayoutCreate(&plan->a, CUDA_R_16F, input_dim, output_dim, input_dim));
    BLAS(cublasLtMatrixLayoutCreate(&plan->b, CUDA_R_16F, input_dim, tokens, input_dim));
    BLAS(cublasLtMatrixLayoutCreate(&plan->c, CUDA_R_16F, output_dim, tokens, output_dim));
    BLAS(cublasLtMatmulPreferenceCreate(&plan->preference));
    BLAS(cublasLtMatmulPreferenceSetAttribute(
        plan->preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes)));
    const uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    BLAS(cublasLtMatmulPreferenceSetAttribute(plan->preference,
                                              CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                              &reduction, sizeof(reduction)));
    BLAS(cublasLtMatmulAlgoGetHeuristic(handle, plan->matmul, plan->a, plan->b, plan->c, plan->c,
                                        plan->preference, kCandidates, plan->options,
                                        &plan->count));
    *count = plan->count;
    if (!plan->count) return -2;
    *result = plan.release();
    return 0;
}

API execute(cudaStream_t stream, Plan *plan, int index, const void *weight, const void *input,
            const void *bias, const void *residual, void *output) {
    return plan->run(stream, index, weight, input, bias, residual, output);
}

API tune(cudaStream_t stream, Plan *plan, const void *weight, const void *input, const void *bias,
         const void *residual, void *output, float *per_call_us) {
    Timer timer;
    CUDA(cudaEventCreate(&timer.start));
    CUDA(cudaEventCreate(&timer.stop));
    constexpr int iterations = 18;
    std::fill_n(per_call_us, plan->count, 1.e9f);
    // Revisit all candidates to reduce clock ramp and WDDM scheduling bias.
    for (int round = 0; round < 3; ++round) {
        for (int index = 0; index < plan->count; ++index) {
            const auto &option = plan->options[index];
            if (option.state != CUBLAS_STATUS_SUCCESS) continue;
            // Split-K is allowed only with FP32 workspace reduction (see make_plan).
            if (plan->run(stream, index, weight, input, bias, residual, output) != 0) continue;
            CUDA(cudaEventRecord(timer.start, stream));
            for (int rep = 0; rep < iterations; ++rep) {
                int rc = plan->run(stream, index, weight, input, bias, residual, output);
                if (rc) return rc;
            }
            CUDA(cudaEventRecord(timer.stop, stream));
            CUDA(cudaEventSynchronize(timer.stop));
            float ms = 0;
            CUDA(cudaEventElapsedTime(&ms, timer.start, timer.stop));
            per_call_us[index] = std::min(per_call_us[index], ms * 1000.f / iterations);
        }
    }
    return 0;
}
API destroy_plan(Plan *plan) {
    delete plan;
    return 0;
}
