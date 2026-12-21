#include "export.cuh"
// Replay an unmodified Torch linearization and nonlinear re-evaluation in
// a CUDA conditional graph. Only a decision and a few vectors are added.
// The damping and gain use double precision, just like the host controller.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#define EXPORT GNM_EXPORT cudaError_t
#define TRY(call)                               \
    do {                                        \
        auto error = (call);                    \
        if (error != cudaSuccess) return error; \
    } while (0)

namespace {
struct Buffers {
    float *action, *damping;
    const float *summary, *trial;
    const float *current_r, *trial_r, *current_uv, *trial_uv;
    float *rotation, *pixels;
    double *status;
    int params, joints, stride, coordinates;
};

struct Limits {
    double initial_damping, minimum, maximum, tolerance;
    int max_accepted, max_attempts;
};

__global__ void begin(Buffers b, Limits lim) {
    b.status[0] = lim.initial_damping;
    b.status[1] = 2.0;
    b.status[2] = b.status[3] = 0.0;
    *b.damping = float(lim.initial_damping);
}

__global__ void commit(Buffers b, Limits lim, cudaGraphConditionalHandle repeat,
                       cudaGraphConditionalHandle relinearize, bool cache) {
    __shared__ int accepted;
    if (threadIdx.x == 0) {
        double before = b.summary[0], after = b.summary[1], prediction = b.summary[2];
        double gain = b.summary[3] != 0.f && prediction > 0. ? (before - after) / prediction : -1.;
        double *state = b.status;
        if (state[2] + state[3] == 0.) state[4] = before;
        accepted = gain > 0. && after < before;
        if (accepted) {
            const double t = 2. * gain - 1.;
            state[0] = fmax(lim.minimum, state[0] * fmax(1. / 3., 1. - t * t * t));
            state[1] = 2.;
            state[2] += 1.;
            state[5] = after;
        } else {
            state[0] = fmin(lim.maximum, state[0] * state[1]);
            state[1] *= 2.;
            state[3] += 1.;
            state[5] = before;
        }
        *b.damping = float(state[0]);
        const bool small = state[2] > 0. && prediction >= 0. && prediction < before * lim.tolerance;
        const bool more = state[2] < lim.max_accepted && state[2] + state[3] < lim.max_attempts;
        if (cache) cudaGraphSetConditional(relinearize, accepted);
        cudaGraphSetConditional(repeat, more && !small);
    }
    __syncthreads();
    // Each thread writes disjoint elements. A rejected trial exposes the
    // measurements at the input, even when the preceding iteration succeeded.
    if (accepted) {
        for (int i = threadIdx.x; i < b.params; i += blockDim.x) b.action[i] = b.trial[i];
    }
    for (int i = threadIdx.x; i < b.joints * 9; i += blockDim.x)
        b.rotation[i] = (accepted ? b.trial_r : b.current_r)[i / 9 * b.stride + i % 9];
    for (int i = threadIdx.x; i < b.coordinates; i += blockDim.x)
        b.pixels[i] = (accepted ? b.trial_uv : b.current_uv)[i];
}

struct OwnedGraph {
    cudaGraph_t value = nullptr;
    ~OwnedGraph() {
        if (value) cudaGraphDestroy(value);
    }
};
}  // namespace

EXPORT clone_attempt(cudaStream_t stream, cudaGraph_t *copy) {
    cudaStreamCaptureStatus state;
    cudaGraph_t capture;
    TRY(cudaStreamGetCaptureInfo(stream, &state, nullptr, &capture));
    if (state != cudaStreamCaptureStatusActive) return cudaErrorInvalidValue;
    return cudaGraphClone(copy, capture);
}

EXPORT build_loop(cudaGraph_t copy, cudaGraph_t linearization, Buffers *buffers, Limits *limits,
                  cudaGraphExec_t *exec) {
    OwnedGraph attempt{copy}, linear{linearization}, root;
    TRY(cudaGraphCreate(&root.value, 0));
    cudaGraphConditionalHandle repeat;
    TRY(cudaGraphConditionalHandleCreate(&repeat, root.value, 1, cudaGraphCondAssignDefault));
    bool cache = linearization != nullptr;
    cudaGraphConditionalHandle relinearize{};
    if (cache) {
        TRY(cudaGraphConditionalHandleCreate(&relinearize, root.value, 1,
                                             cudaGraphCondAssignDefault));
    }
    void *args[] = {buffers, limits, &repeat, &relinearize, &cache};
    cudaKernelNodeParams kernel{};
    kernel.func = reinterpret_cast<void *>(begin);
    kernel.gridDim = kernel.blockDim = dim3(1);
    kernel.kernelParams = args;
    cudaGraphNode_t init, loop, step, update;
    TRY(cudaGraphAddKernelNode(&init, root.value, nullptr, 0, &kernel));
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = repeat;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.size = 1;
    TRY(cudaGraphAddNode(&loop, root.value, &init, 1, &params));
    cudaGraph_t body = params.conditional.phGraph_out[0];
    if (cache) {
        // A rejection modifies only damping. Reuse the undamped H, gradient
        // and objective at the current state until a trial is accepted.
        cudaGraphNode_t update_linear, evaluate;
        cudaGraphNodeParams choose{};
        choose.type = cudaGraphNodeTypeConditional;
        choose.conditional.handle = relinearize;
        choose.conditional.type = cudaGraphCondTypeIf;
        choose.conditional.size = 1;
        TRY(cudaGraphAddNode(&update_linear, body, nullptr, 0, &choose));
        TRY(cudaGraphAddChildGraphNode(&evaluate, choose.conditional.phGraph_out[0], nullptr, 0,
                                       linear.value));
        TRY(cudaGraphAddChildGraphNode(&step, body, &update_linear, 1, attempt.value));
    } else {
        TRY(cudaGraphAddChildGraphNode(&step, body, nullptr, 0, attempt.value));
    }
    kernel.func = reinterpret_cast<void *>(commit);
    kernel.blockDim = dim3(256);
    TRY(cudaGraphAddKernelNode(&update, body, &step, 1, &kernel));
    return cudaGraphInstantiate(exec, root.value, 0);
}
EXPORT launch_loop(cudaStream_t stream, cudaGraphExec_t exec) {
    return cudaGraphLaunch(exec, stream);
}
EXPORT destroy_loop(cudaGraphExec_t exec) { return cudaGraphExecDestroy(exec); }
