#include <hip/hip_runtime.h>
#include <stdint.h>

typedef uint16_t bf16_t;

__device__ __forceinline__ float bf2f(bf16_t v) { return __uint_as_float(((uint32_t)v) << 16); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}

__device__ __forceinline__ float block_sum256(float v, float* sh) {
    v = warp_sum(v);
    __syncthreads();
    if (threadIdx.x % 32 == 0) sh[threadIdx.x / 32] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < 8; ++i) r += sh[i];
    return r;
}

extern "C" __global__ void layernorm(float* out, const float* x, const bf16_t* w, const bf16_t* b, int n, float eps) {
    __shared__ float sh[8];
    const float* xr = x + (size_t)blockIdx.x * n;
    float* yr = out + (size_t)blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) s += xr[i];
    const float mean = block_sum256(s, sh) / n;
    float v = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) v += (xr[i] - mean) * (xr[i] - mean);
    const float inv = rsqrtf(block_sum256(v, sh) / n + eps);
    for (int i = threadIdx.x; i < n; i += 256) yr[i] = (xr[i] - mean) * inv * bf2f(w[i]) + bf2f(b[i]);
}

// act: 0 = none, 1 = gelu tanh, 2 = gelu erf. y[t, n] = act(y[t, n] + bias[n])
extern "C" __global__ void bias_act(float* y, const bf16_t* bias, int T, int N, int act) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)T * N) return;
    float v = y[i] + bf2f(bias[i % N]);
    if (act == 1) v = 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    else if (act == 2) v = 0.5f * v * (1.f + erff(v * 0.7071067811865476f));
    y[i] = v;
}

// In-place 2D rope on q and k of packed qkv [P, 3, H, D] (D = 72): angle(d) uses h for d%(D/2) < D/4, w otherwise.
extern "C" __global__ void vision_rope(float* qkv, const int* hw, int H, int D, float theta) {
    const int p = blockIdx.x, h = blockIdx.y, which = blockIdx.z;
    const int d = threadIdx.x;
    __shared__ float xs[128];
    float* base = qkv + ((size_t)p * 3 + which) * H * D + (size_t)h * D;
    if (d < D) xs[d] = base[d];
    __syncthreads();
    if (d >= D) return;
    const int half = D / 2, quarter = D / 4;
    const int e = d % half;
    const int j = e % quarter;
    const float pos = (float)(e < quarter ? hw[p * 2] : hw[p * 2 + 1]);
    const float inv = 1.0f / powf(theta, (float)(2 * j) / (float)half);
    const float a = pos * inv, c = cosf(a), s = sinf(a);
    base[d] = d < half ? xs[d] * c - xs[d + half] * s : xs[d] * c + xs[d - half] * s;
}

// ---- Inkling-2's tower (issue #74) ----

// The 40x40 tiles the processor hands over become one row per native patch, in the tower's order: tile-major, then
// the `merge x merge` patches inside it. A tile is [40][40][3] row-major (channel last); a patch is [20][20][3].
extern "C" __global__ void __launch_bounds__(256) inkling2_vision_split(float* out, const float* tiles, int patches,
                                                                      int tile_side, int patch_side, int merge) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    const int dim = patch_side * patch_side * 3;
    if (i >= (long long)patches * dim) return;
    const int p = (int)(i / dim), e = (int)(i % dim);
    // Which tile, and which sub-patch of it, this row and element belong to.
    const int per = merge * merge, tile = p / per, sub = p % per;
    const int rows = patch_side * patch_side;
    const int y = (e / 3) / patch_side, x = (e / 3) % patch_side, ch = e % 3;
    const int sy = (sub / merge) * patch_side + y, sx = (sub % merge) * patch_side + x;
    out[i] = tiles[((size_t)tile * tile_side + sy) * tile_side * 3 + sx * 3 + ch];
}

// The axial RoPE of the tower: the first half of the head dims turns with the column, the second with the row, one
// pair of interleaved dims per frequency (`inv = theta^(-2j/(D/2))`). `hw` is [rows, 2] of (row, col) — 1-based for
// the patches, (0, 0) for the class token.
extern "C" __global__ void __launch_bounds__(128) inkling2_vision_rope(float* x, const int* hw, int rows, int H, int D,
                                                                     float theta) {
    __shared__ float xs[128];
    const int p = blockIdx.x, h = blockIdx.y;
    const int d = threadIdx.x;
    float* base = x + ((size_t)p * H + h) * D;
    // The two halves of a pair are read before anything is written: staging the row keeps a partner from being
    // rotated twice, which is what the in-place version did (the Qwen kernel stages it for the same reason).
    if (d < D) xs[d] = base[d];
    __syncthreads();
    if (d >= D) return;
    const int half = D / 2;
    const int axis = d < half ? 1 : 0;  // 1 = column (w), 0 = row (h)
    const int e = d % half;
    const float pos = (float)hw[p * 2 + axis];
    const float inv = 1.0f / powf(theta, (float)(2 * (e / 2)) / (float)half);
    const float a = pos * inv, co = cosf(a), si = sinf(a);
    const float x0 = xs[d & ~1], x1 = xs[d | 1];
    base[d] = (d & 1) ? x1 * co + x0 * si : x0 * co - x1 * si;
}

// Bidirectional attention of one image: out [rows, H, D] from q, k, v of the same shape. One block per (row, head),
// the eight warps splitting the keys and the partials merged at the end (the same shape as `vision_attention`, which
// needs q, k and v in one fused block; the tower keeps them apart).
extern "C" __global__ void inkling2_vision_attn(float* out, const float* q, const float* k, const float* v, int P,
                                               int H, int D, float scale) {
    __shared__ float s_m[8], s_l[8];
    __shared__ float s_acc[8][96];
    const int p = blockIdx.x, h = blockIdx.y;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    float qv[3], acc[3] = {0.f, 0.f, 0.f};
    for (int i = 0; i < 3; ++i) {
        const int d = lane + 32 * i;
        qv[i] = d < D ? q[((size_t)p * H + h) * D + d] * scale : 0.f;
    }
    float m = -INFINITY, l = 0.f;
    for (int j = warp; j < P; j += 8) {
        const float* kr = k + ((size_t)j * H + h) * D;
        float s = 0.f;
        for (int i = 0; i < 3; ++i) {
            const int d = lane + 32 * i;
            if (d < D) s += qv[i] * kr[d];
        }
        s = warp_sum(s);
        const float mn = fmaxf(m, s), c = __expf(m - mn), pr = __expf(s - mn);
        l = l * c + pr;
        const float* vr = v + ((size_t)j * H + h) * D;
        for (int i = 0; i < 3; ++i) {
            const int d = lane + 32 * i;
            acc[i] = acc[i] * c + (d < D ? pr * vr[d] : 0.f);
        }
        m = mn;
    }
    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
    for (int i = 0; i < 3; ++i) {
        const int d = lane + 32 * i;
        if (d < 96) s_acc[warp][d] = acc[i];
    }
    __syncthreads();
    const int d = threadIdx.x;
    if (d >= D) return;
    float M = -INFINITY;
    for (int w = 0; w < 8; ++w) M = fmaxf(M, s_m[w]);
    float L = 0.f, o = 0.f;
    for (int w = 0; w < 8; ++w) {
        if (s_m[w] == -INFINITY) continue;
        const float f = __expf(s_m[w] - M);
        L += s_l[w] * f;
        o += s_acc[w][d] * f;
    }
    out[((size_t)p * H + h) * D + d] = o / L;
}

// x[i] += lambda[i % n] * y[i]: the tower's per-channel layer scale before the residual add.
extern "C" __global__ void inkling2_vision_scale_add(float* x, const float* y, const bf16_t* lambda, long long total,
                                                     int n) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i < total) x[i] += bf2f(lambda[i % n]) * y[i];
}

// Bidirectional attention within one image. qkv [P, 3, H, D], out [P, H, D]; D <= 96.
extern "C" __global__ void vision_attention(float* out, const float* qkv, int P, int H, int D, float scale) {
    __shared__ float s_m[8], s_l[8];
    __shared__ float s_acc[8][96];
    const int p = blockIdx.x, h = blockIdx.y;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const size_t row = (size_t)3 * H * D;
    float q[3], acc[3] = {0.f, 0.f, 0.f};
    for (int i = 0; i < 3; ++i) {
        const int d = lane + 32 * i;
        q[i] = d < D ? qkv[p * row + (size_t)h * D + d] * scale : 0.f;
    }
    float m = -INFINITY, l = 0.f;
    for (int j = warp; j < P; j += 8) {
        const float* kr = qkv + j * row + (size_t)H * D + (size_t)h * D;
        float s = 0.f;
        for (int i = 0; i < 3; ++i) {
            const int d = lane + 32 * i;
            if (d < D) s += q[i] * kr[d];
        }
        s = warp_sum(s);
        const float mn = fmaxf(m, s), c = __expf(m - mn), pr = __expf(s - mn);
        l = l * c + pr;
        const float* vr = kr + (size_t)H * D;
        for (int i = 0; i < 3; ++i) {
            const int d = lane + 32 * i;
            acc[i] = acc[i] * c + (d < D ? pr * vr[d] : 0.f);
        }
        m = mn;
    }
    if (lane == 0) { s_m[warp] = m; s_l[warp] = l; }
    for (int i = 0; i < 3; ++i) {
        const int d = lane + 32 * i;
        if (d < 96) s_acc[warp][d] = acc[i];
    }
    __syncthreads();
    const int d = threadIdx.x;
    if (d >= D) return;
    float M = -INFINITY;
    for (int w = 0; w < 8; ++w) M = fmaxf(M, s_m[w]);
    float L = 0.f, o = 0.f;
    for (int w = 0; w < 8; ++w) {
        if (s_m[w] == -INFINITY) continue;
        const float f = __expf(s_m[w] - M);
        L += s_l[w] * f;
        o += s_acc[w][d] * f;
    }
    out[((size_t)p * H + h) * D + d] = o / L;
}

// gfx11 matrix cores only: not emitted for a target without them (gfx90c), whose profile never selects it.
#if __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32)
// The same attention on WMMA (f16 operands, fp32 accumulation, online softmax in base 2): one block per 64 queries
// of one head, four waves of 16 queries, keys staged 64 at a time. D <= 80, padded to 80 with zeros.
typedef _Float16 vh16 __attribute__((ext_vector_type(16)));
typedef float vf8 __attribute__((ext_vector_type(8)));

extern "C" __global__ void __launch_bounds__(128) vision_attention_wmma(float* out, const float* qkv, int P, int H, int D,
                                                                       float scale) {
    constexpr int DP = 80, KT = 64, NF = DP / 16;
    __shared__ __attribute__((aligned(16))) _Float16 ks[KT][DP + 8];
    __shared__ __attribute__((aligned(16))) _Float16 vt[DP][KT + 8];
    __shared__ __attribute__((aligned(16))) _Float16 ps[4][16][KT + 8];
    const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
    const int h = blockIdx.y, q0 = blockIdx.x * 64 + wave * 16;
    const size_t row = (size_t)3 * H * D;
    // A operands: lane l holds query q0 + l % 16, 16 dims per fragment, pre-scaled for exp2.
    vh16 qa[NF];
    {
        const float qs = scale * 1.4426950408889634f;
        const float* qr = qkv + (size_t)min(q0 + lane % 16, P - 1) * row + (size_t)h * D;
#pragma unroll
        for (int f = 0; f < NF; ++f)
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int d = f * 16 + i;
                qa[f][i] = (_Float16)(d < D ? qr[d] * qs : 0.f);
            }
    }
    vf8 o[NF];
#pragma unroll
    for (int f = 0; f < NF; ++f) o[f] = (vf8){0, 0, 0, 0, 0, 0, 0, 0};
    // Accumulator element i of a lane is row 2 i + lane / 16 and column lane % 16.
    float m[8], l[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.f;
    }
    for (int k0 = 0; k0 < P; k0 += KT) {
        __syncthreads();
        for (int e = tid; e < KT * DP; e += 128) {
            const int r = e / DP, d = e % DP, j = k0 + r;
            float kv = 0.f, vv = 0.f;
            if (j < P && d < D) {
                const float* kr = qkv + (size_t)j * row + (size_t)H * D + (size_t)h * D;
                kv = kr[d];
                vv = kr[(size_t)H * D + d];
            }
            ks[r][d] = (_Float16)kv;
            vt[d][r] = (_Float16)vv;
        }
        __syncthreads();
        vf8 s[4];
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            s[f] = (vf8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int c = 0; c < NF; ++c) {
                const vh16 b = *(const vh16*)&ks[f * 16 + lane % 16][c * 16];
                s[f] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa[c], b, s[f]);
            }
            if (k0 + f * 16 + lane % 16 >= P)
#pragma unroll
                for (int i = 0; i < 8; ++i) s[f][i] = -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float mx = fmaxf(fmaxf(s[0][i], s[1][i]), fmaxf(s[2][i], s[3][i]));
            for (int x = 1; x < 16; x <<= 1) mx = fmaxf(mx, __shfl_xor(mx, x, 32));
            const float mn = fmaxf(m[i], mx), c = exp2f(m[i] - mn);
            float sum = 0.f;
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const float p = exp2f(s[f][i] - mn);
                s[f][i] = p;
                sum += p;
            }
            for (int x = 1; x < 16; x <<= 1) sum += __shfl_xor(sum, x, 32);
            l[i] = l[i] * c + sum;
            m[i] = mn;
#pragma unroll
            for (int f = 0; f < NF; ++f) o[f][i] *= c;
        }
        // The probabilities go through LDS to become A operands (row per lane instead of column per lane).
#pragma unroll
        for (int f = 0; f < 4; ++f)
#pragma unroll
            for (int i = 0; i < 8; ++i) ps[wave][2 * i + lane / 16][f * 16 + lane % 16] = (_Float16)s[f][i];
        __syncthreads();
#pragma unroll
        for (int kc = 0; kc < KT / 16; ++kc) {
            const vh16 pa = *(const vh16*)&ps[wave][lane % 16][kc * 16];
#pragma unroll
            for (int f = 0; f < NF; ++f) {
                const vh16 b = *(const vh16*)&vt[f * 16 + lane % 16][kc * 16];
                o[f] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, b, o[f]);
            }
        }
    }
#pragma unroll
    for (int f = 0; f < NF; ++f)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q = q0 + 2 * i + lane / 16, d = f * 16 + lane % 16;
            if (q < P && d < D) out[((size_t)q * H + h) * D + d] = o[f][i] / l[i];
        }
}
#endif
