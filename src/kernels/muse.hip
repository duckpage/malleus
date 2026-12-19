// Muse Glimmer dense text operations. These deliberately do not share Qwen's
// hardcoded 256-wide attention preparation or fused q/gate projection.
#include <hip/hip_runtime.h>
#include <stdint.h>
typedef uint16_t muse_bf16;
__device__ __forceinline__ float muse_f32(muse_bf16 x) { return __uint_as_float((uint32_t)x << 16); }
__device__ __forceinline__ float muse_sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float muse_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor(x, d, 32);
    return x;
}

extern "C" __global__ void muse_embed_norm(float* y, int n, float eps) {
    float* row = y + (size_t)blockIdx.x * n;
    __shared__ float red[4];
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += 128) ss += row[i] * row[i];
    ss = muse_sum(ss);
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = ss;
    __syncthreads();
    const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / n + eps);
    for (int i = threadIdx.x; i < n; i += 128) row[i] *= inv;
}

// Weightless Q/K normalization, Q scale and rotate-half RoPE. NoPE passes
// use_rope=0. K is fp16 [kv-head, 32-token block, dim/8, 32 tokens, 8 dims].
// V uses the corresponding [dim, 8-token group] layout.
extern "C" __global__ void muse_attn_prep(float* q, _Float16* kc, _Float16* vt,
                                         const float* qp, const float* kp, const float* vp,
                                         const int* pos, const int* base, int nh, int nkv,
                                         int hd, int ctx, int use_rope, float eps, float theta,
                                         float qk_scale) {
    __shared__ float red[4];
    __shared__ float xs[128];
    const int t = blockIdx.x / (nh + nkv), h = blockIdx.x % (nh + nkv), d = threadIdx.x;
    const bool query = h < nh;
    const int kh = query ? 0 : h - nh;
    const int src_h = query ? h : kh;
    float x = query ? qp[((size_t)t * nh + h) * hd + d] : kp[((size_t)t * nkv + src_h) * hd + d];
    float ss = muse_sum(x * x);
    if (d % 32 == 0) red[d / 32] = ss;
    __syncthreads();
    const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)hd + eps);
    x *= inv * (query ? qk_scale : 1.f);
    xs[d] = x;
    __syncthreads();
    if (use_rope) {
        const int half = hd / 2;
        const float f = 1.f / powf(theta, (float)(2 * (d % half)) / hd);
        const float a = (float)pos[t * 3] * f;
        const float c = cosf(a), s = sinf(a);
        x = d < half ? xs[d] * c - xs[d + half] * s : xs[d] * c + xs[d - half] * s;
    }
    if (query) {
        q[((size_t)t * nh + h) * hd + d] = x;
    } else {
        const int p = *base + t;
        const size_t ka = (size_t)kh * ctx * hd + (size_t)(p / 32) * hd * 32 + (size_t)(d / 8) * 256 +
                          (size_t)(p % 32) * 8 + d % 8;
        kc[ka] = (_Float16)x;
        const float v = vp[((size_t)t * nkv + kh) * hd + d];
        vt[(size_t)kh * ctx * hd + (size_t)(p / 32) * hd * 32 + (size_t)(p % 32 / 8) * hd * 8 +
           (size_t)d * 8 + p % 8] = (_Float16)v;
    }
}

// One query/head per block. A 128-thread block computes one key's score
// at a time, then applies the online softmax and weighted V accumulation.
extern "C" __global__ void muse_attn(float* out, const float* q, const _Float16* kc,
                                    const _Float16* vt, const int* base, int T, int nh, int nkv,
                                    int hd, int ctx, int window, float scale) {
    __shared__ float score, m, sum, correction, qs[128], red[4];
    const int t = blockIdx.x / nh, h = blockIdx.x % nh, kh = h / (nh / nkv), d = threadIdx.x;
    const int p = *base + t;
    const int first = window > 0 ? max(0, p - window + 1) : 0;
    qs[d] = q[((size_t)t * nh + h) * hd + d] * scale;
    if (d == 0) { m = -INFINITY; sum = 0.f; }
    __syncthreads();
    float o = 0.f;
    for (int key = first; key <= p; ++key) {
        if (d == 0) score = 0.f;
        __syncthreads();
        const _Float16* kb = kc + (size_t)kh * ctx * hd + (size_t)(key / 32) * hd * 32 +
                            (size_t)(d / 8) * 256 + (size_t)(key % 32) * 8 + d % 8;
        float dot = muse_sum(qs[d] * (float)*kb);
        if (d % 32 == 0) red[d / 32] = dot;
        __syncthreads();
        if (d == 0) {
            score = red[0] + red[1] + red[2] + red[3];
            const float nm = fmaxf(m, score);
            correction = m == -INFINITY ? 0.f : __expf(m - nm);
            sum = sum * correction + __expf(score - nm);
            score = __expf(score - nm);
            m = nm;
        }
        __syncthreads();
        const _Float16* vb = vt + (size_t)kh * ctx * hd + (size_t)(key / 32) * hd * 32 +
                            (size_t)(key % 32 / 8) * hd * 8 + d * 8 + key % 8;
        o = o * correction + score * (float)*vb;
        __syncthreads();
    }
    out[((size_t)t * nh + h) * hd + d] = o / sum;
}

extern "C" __global__ void muse_attn_gate(float* attn, const float* gate, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) attn[i] *= muse_sigmoid(gate[i]);
}

extern "C" __global__ void muse_rmsnorm(float* out, const float* x, const muse_bf16* w,
                                       int n, float eps, int accumulate) {
    __shared__ float red[8];
    const float* row = x + (size_t)blockIdx.x * n;
    float* dst = out + (size_t)blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) ss += row[i] * row[i];
    ss = muse_sum(ss);
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = ss;
    __syncthreads();
    float total = 0.f;
    for (int i = 0; i < 8; ++i) total += red[i];
    const float inv = rsqrtf(total / n + eps);
    for (int i = threadIdx.x; i < n; i += 256) {
        const float v = row[i] * inv * (1.f + muse_f32(w[i]));
        dst[i] = accumulate ? dst[i] + v : v;
    }
}

extern "C" __global__ void muse_logit_softcap(float* x, int n, float mult, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] * mult / cap);
}
