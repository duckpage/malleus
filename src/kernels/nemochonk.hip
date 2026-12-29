// NemoChonk-Nano (Mistral 5): the pieces of its graph the other families do not have (#359). The first versions are
// written for correctness against scripts/nemochonk_ref.py; the speed work comes after the golden.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

typedef uint16_t bf16_t;

__device__ __forceinline__ float bf2f(bf16_t v) { return __uint_as_float(((uint32_t)v) << 16); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }

// fdot2 where the target has it (dot10-insts); two fp32 FMAs on one without (gfx90c), the same products (#382).
template <typename H2>
__device__ __forceinline__ float nc_fdot2(H2 a, H2 b, float c) {
#if __has_builtin(__builtin_amdgcn_fdot2)
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    return fmaf((float)a.y, (float)b.y, fmaf((float)a.x, (float)b.x, c));
#endif
}

__device__ __forceinline__ float warp_sum32(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}

template <int NT>
__device__ __forceinline__ float block_sum_nc(float v, float* sh) {
    v = warp_sum32(v);
    const int w = threadIdx.x / 32, l = threadIdx.x % 32;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < NT / 32; ++i) r += sh[i];
    return r;
}

// ---- the wide residual: three streams [T, 3, H] ----

// out[t] = sum_s sigmoid(read[s]) * S[t, s], then RMSNorm with `w`: the input of a sublayer.
extern "C" __global__ void __launch_bounds__(256) nc_wide_read(float* out, const float* S, const bf16_t* read,
                                                               const bf16_t* w, int H, float eps) {
    __shared__ float sh[8];
    const int t = blockIdx.x;
    const float f0 = sigm(bf2f(read[0])), f1 = sigm(bf2f(read[1])), f2 = sigm(bf2f(read[2]));
    const float* s = S + (size_t)t * 3 * H;
    float* o = out + (size_t)t * H;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += 256) {
        const float m = f0 * s[i] + f1 * s[H + i] + f2 * s[2 * H + i];
        o[i] = m;
        ss += m * m;
    }
    const float inv = rsqrtf(block_sum_nc<256>(ss, sh) / H + eps);
    for (int i = threadIdx.x; i < H; i += 256) o[i] = o[i] * inv * bf2f(w[i]);
}

// S[t, s] = S[t, s] * (1 - max_forget * sigmoid(-retention[s])) + 2 * sigmoid(write[s]) * u[t] (+ u2[t]).
extern "C" __global__ void __launch_bounds__(256) nc_wide_write(float* S, const float* u, const float* u2,
                                                                const bf16_t* write, const bf16_t* retention,
                                                                float max_forget, int T, int H) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)T * H) return;
    const size_t t = i / H, c = i % H;
    float up = u[i];
    if (u2) up += u2[i];
    for (int s = 0; s < 3; ++s) {
        const float keep = 1.f - max_forget * sigm(-bf2f(retention[s]));
        const float wr = 2.f * sigm(bf2f(write[s]));
        float* p = S + (t * 3 + s) * H + c;
        *p = *p * keep + wr * up;
    }
}

// The streams of a new row: three copies of its embedding.
extern "C" __global__ void __launch_bounds__(256) nc_streams_init(float* S, const float* x, int T, int H) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)T * H) return;
    const size_t t = i / H, c = i % H;
    const float v = x[i];
    for (int s = 0; s < 3; ++s) S[(t * 3 + s) * H + c] = v;
}

// ---- feed-forward pieces ----

// x = relu(clamp * tanh(x / clamp))^2, in place.
extern "C" __global__ void __launch_bounds__(256) nc_relu2(float* x, float clamp, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float c = clamp * tanhf(x[i] / clamp);
    const float r = c > 0.f ? c : 0.f;
    x[i] = r * r;
}

// Plain RMSNorm of `rows` rows of `n` with an f32-or-bf16 weight (bf16 here): the latent norm of the routed experts.
extern "C" __global__ void __launch_bounds__(256) nc_rmsnorm(float* out, const float* x, const bf16_t* w, int n,
                                                             float eps) {
    __shared__ float sh[8];
    const float* xr = x + (size_t)blockIdx.x * n;
    float* yr = out + (size_t)blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) ss += xr[i] * xr[i];
    const float inv = rsqrtf(block_sum_nc<256>(ss, sh) / n + eps);
    for (int i = threadIdx.x; i < n; i += 256) yr[i] = xr[i] * inv * bf2f(w[i]);
}

// ---- MXFP4 routed experts ----

// The e2m1 levels times two (0 1 2 3 4 6 8 12) as nibbles of one constant: a local table compiles to scratch memory,
// a load per weight.
__device__ __forceinline__ float e2m1(uint32_t n) {
    const float v = (float)((0xC8643210u >> ((n & 7) * 4)) & 15) * 0.5f;
    return (n & 8) ? -v : v;
}

// One expert's projection in MXFP4: `q` [N, K/2] e2m1 pairs (low nibble first), `s` [N, K/32] e8m0. Row r reads
// x[xrows ? xrows[r] : r] and writes row r of `out` (mode 0), the same with the clamped squared ReLU (mode 1), or adds
// `wts[r] * value` into out[orows[r]] (mode 2, the down projection's weighted combine). One warp per output.
extern "C" __global__ void __launch_bounds__(256) nc_mxfp4_gemv(float* out, const float* x, const int* xrows,
                                                                const int* orows, const float* wts,
                                                                const uint8_t* q, const uint8_t* s, int R, int N,
                                                                int K, int mode, float clamp) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int n = blockIdx.x * 8 + warp;
    const int r = blockIdx.y;
    if (n >= N || r >= R) return;
    const float* xr = x + (size_t)(xrows ? xrows[r] : r) * K;
    const uint8_t* qn = q + (size_t)n * (K / 2);
    const uint8_t* sn = s + (size_t)n * (K / 32);
    float acc = 0.f;
    for (int g = lane; g < K / 32; g += 32) {
        const float sc = __uint_as_float(((uint32_t)sn[g]) << 23);
        const uint8_t* qb = qn + g * 16;
        const float* xb = xr + g * 32;
        float part = 0.f;
        for (int j = 0; j < 16; ++j) {
            const uint32_t b = qb[j];
            part += e2m1(b & 15) * xb[2 * j] + e2m1(b >> 4) * xb[2 * j + 1];
        }
        acc += part * sc;
    }
    acc = warp_sum32(acc);
    if (lane) return;
    if (mode == 1) {
        const float c = clamp * tanhf(acc / clamp);
        const float v = c > 0.f ? c : 0.f;
        out[(size_t)r * N + n] = v * v;
    } else if (mode == 2) {
        atomicAdd(out + (size_t)orows[r] * N + n, wts[r] * acc);
    } else {
        out[(size_t)r * N + n] = acc;
    }
}

// ---- Gated DeltaProduct ----

// Causal depthwise convolution (kernel 4) with SiLU over `T` rows of `C` channels; `state` [C, 3] holds the three
// previous rows of each channel and is advanced. `x` and `y` may be the same buffer only for T == 1. `snap` (a verify,
// may be null): the state after each row, [T, C, 3] at channel offset `soff` of rows `sstride` channels wide.
// gridDim.y > 1 (prefill, no snap, chunks of >= 3 rows): a row needs only the three inputs before it, so the rows
// split into chunks; the first chunk alone reads and then advances `state`, the others read x (#371).
extern "C" __global__ void __launch_bounds__(256) nc_conv_silu(float* y, const float* x, float* state, const bf16_t* w,
                                                               int T, int C, int xstride, int ystride, float* snap,
                                                               int soff, int sstride) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const int tc = (T + gridDim.y - 1) / gridDim.y, t0 = blockIdx.y * tc, t1 = min(T, t0 + tc);
    if (t0 >= T) return;
    float p0, p1, p2;
    if (t0 == 0) {
        p0 = state[c * 3], p1 = state[c * 3 + 1], p2 = state[c * 3 + 2];
    } else {
        p0 = x[(size_t)(t0 - 3) * xstride + c], p1 = x[(size_t)(t0 - 2) * xstride + c],
        p2 = x[(size_t)(t0 - 1) * xstride + c];
    }
    const float w0 = bf2f(w[c * 4]), w1 = bf2f(w[c * 4 + 1]), w2 = bf2f(w[c * 4 + 2]), w3 = bf2f(w[c * 4 + 3]);
    for (int t = t0; t < t1; ++t) {
        const float v = x[(size_t)t * xstride + c];
        const float o = w0 * p0 + w1 * p1 + w2 * p2 + w3 * v;
        y[(size_t)t * ystride + c] = silu_f(o);
        p0 = p1;
        p1 = p2;
        p2 = v;
        if (snap) {
            float* sp = snap + ((size_t)t * sstride + soff + c) * 3;
            sp[0] = p0;
            sp[1] = p1;
            sp[2] = p2;
        }
    }
    if (blockIdx.y) return;
    if (gridDim.y > 1) {
        p0 = x[(size_t)(T - 3) * xstride + c], p1 = x[(size_t)(T - 2) * xstride + c],
        p2 = x[(size_t)(T - 1) * xstride + c];
    }
    state[c * 3] = p0;
    state[c * 3 + 1] = p1;
    state[c * 3 + 2] = p2;
}

// The recurrence of one layer over `T` tokens; one block per head, one thread per value row (Dv = 64), Dk = 128.
// Per token: the state decays by exp(-exp(A_log) * softplus(decay + dt_bias)), then takes `nh` delta-rule updates
// S += beta_j * (v_j - S k_j) k_j^T with k_j L2-normalised and beta_j = sigmoid(logit), then is read with the
// L2-normalised q scaled by Dk^-0.5. `qkv` rows are [q (H*Dk) | k (H*nh*Dk) | v (H*nh*Dv)], already convolved.
// `snap` (a verify, may be null): the state after each token, [T, H, Dv, Dk].
extern "C" __global__ void __launch_bounds__(64) nc_gdp(float* out, float* state, const float* qkv, int qkv_stride,
                                                        const float* decay, const float* beta,
                                                        const bf16_t* a_log, const bf16_t* dt_bias, int T, int H,
                                                        int nh, float* snap) {
    constexpr int DK = 128, DV = 64;
    __shared__ float kq[DK];
    __shared__ float red[2];
    const int h = blockIdx.x, r = threadIdx.x;
    float S[DK];
    float* st = state + ((size_t)h * DV + r) * DK;
    for (int i = 0; i < DK; ++i) S[i] = st[i];
    const float A = __expf(bf2f(a_log[h]));
    const float dtb = bf2f(dt_bias[h]);
    const int qoff = 0, koff = H * DK, voff = H * DK + H * nh * DK;
    for (int t = 0; t < T; ++t) {
        const float* row = qkv + (size_t)t * qkv_stride;
        const float d = decay[(size_t)t * H + h] + dtb;
        const float sp = d > 20.f ? d : log1pf(__expf(d));
        const float g = __expf(-A * sp);
        for (int i = 0; i < DK; ++i) S[i] *= g;
        for (int j = 0; j < nh; ++j) {
            const float* kj = row + koff + (h * nh + j) * DK;
            // The L2 norm of k_j: two threads' worth of partial sums per lane, reduced in LDS.
            __syncthreads();
            kq[r] = kj[r];
            kq[r + DV] = kj[r + DV];
            __syncthreads();
            if (r == 0) {
                float ss = 0.f;
                for (int i = 0; i < DK; ++i) ss += kq[i] * kq[i];
                red[0] = rsqrtf(ss + 1e-6f);
            }
            __syncthreads();
            const float kn = red[0];
            float dot = 0.f;
            for (int i = 0; i < DK; ++i) dot += S[i] * kq[i] * kn;
            const float vj = row[voff + (h * nh + j) * DV + r];
            const float b = sigm(beta[((size_t)t * H + h) * nh + j]);
            const float e = b * (vj - dot);
            for (int i = 0; i < DK; ++i) S[i] += e * kq[i] * kn;
        }
        __syncthreads();
        kq[r] = row[qoff + h * DK + r];
        kq[r + DV] = row[qoff + h * DK + r + DV];
        __syncthreads();
        if (r == 0) {
            float ss = 0.f;
            for (int i = 0; i < DK; ++i) ss += kq[i] * kq[i];
            red[1] = rsqrtf(ss + 1e-6f) * rsqrtf((float)DK);
        }
        __syncthreads();
        const float qn = red[1];
        float o = 0.f;
        for (int i = 0; i < DK; ++i) o += S[i] * kq[i];
        out[((size_t)t * H + h) * DV + r] = o * qn;
        if (snap) {
            float* sp = snap + (((size_t)t * H + h) * DV + r) * DK;
            for (int i = 0; i < DK; ++i) sp[i] = S[i];
        }
    }
    for (int i = 0; i < DK; ++i) st[i] = S[i];
}

// out = RMSNorm_d(x * silu(z)) * w, per row of `d` (one head), the weight indexed by the head (row % H).
extern "C" __global__ void __launch_bounds__(64) nc_gated_norm(float* out, const float* x, const float* z,
                                                               int zstride, const bf16_t* w, int H, int d, float eps) {
    __shared__ float sh[2];
    const int row = blockIdx.x, i = threadIdx.x;
    const int t = row / H, h = row % H;
    const float y = x[(size_t)row * d + i] * silu_f(z[(size_t)t * zstride + h * d + i]);
    float ss = warp_sum32(y * y);
    if (i % 32 == 0) sh[i / 32] = ss;
    __syncthreads();
    const float inv = rsqrtf((sh[0] + sh[1]) / d + eps);
    out[(size_t)row * d + i] = y * inv * bf2f(w[h * d + i]);
}

// ---- sparse MQA ----

// K and V of each new row into the fp16 cache at pos0 in the layout the gather attention reads: K blocked
// [ctx/32][dim/8][32 keys][8 dims], V row-major [pos][256]. One block per row, one thread per dimension.
extern "C" __global__ void __launch_bounds__(256) nc_kv_store(_Float16* kc, _Float16* vr, const float* k,
                                                              const float* v, int pos0) {
    const int t = blockIdx.x, d = threadIdx.x, p = pos0 + t;
    kc[(size_t)(p / 32) * 256 * 32 + (size_t)(d / 8) * 256 + (size_t)(p % 32) * 8 + (d % 8)] =
        (_Float16)k[(size_t)t * 256 + d];
    vr[(size_t)p * 256 + d] = (_Float16)v[(size_t)t * 256 + d];
}

// cnt[t] = the keys query t reads: every earlier one up to `topk`, then the indexer's `topk`.
extern "C" __global__ void __launch_bounds__(256) nc_gather_cnt(int* cnt, int T, int pos0, int topk) {
    const int t = blockIdx.x * 256 + threadIdx.x;
    if (t < T) cnt[t] = min(pos0 + t + 1, topk);
}

// nc_gdp with 4 threads a state row, each holding 32 of its 128 columns, the dots reduced over the 4 lanes; the keys
// and the query of 16 tokens staged at once and normalized by a warp a row. The token loop is a chain of dependent
// steps: this cuts each dot's chain from 128 to 32 and takes the norms off one thread (#371). nh <= 3.
#define NC_GT 16
extern "C" __global__ void __launch_bounds__(256) nc_gdp4(float* out, float* state, const float* qkv, int qkv_stride,
                                                          const float* decay, const float* beta,
                                                          const bf16_t* a_log, const bf16_t* dt_bias, int T, int H,
                                                          int nh, float* snap) {
    constexpr int DK = 128, DV = 64, P = 4, C = DK / P;
    __shared__ float ks[NC_GT][4][DK];
    __shared__ float nrm[NC_GT][4];
    const int h = blockIdx.x, tid = threadIdx.x, r = tid / P, p = tid % P;
    float S[C];
    float* st = state + ((size_t)h * DV + r) * DK + p * C;
    for (int i = 0; i < C; ++i) S[i] = st[i];
    const float A = __expf(bf2f(a_log[h]));
    const float dtb = bf2f(dt_bias[h]);
    const int qoff = 0, koff = H * DK, voff = H * DK + H * nh * DK;
    const int nr = nh + 1;  // the token's keys, then its query
    for (int t0 = 0; t0 < T; t0 += NC_GT) {
        const int nt = min(NC_GT, T - t0);
        __syncthreads();
        for (int i = tid; i < nt * nr * DK; i += 256) {
            const int tt = i / (nr * DK), j = (i / DK) % nr, c = i % DK;
            const float* row = qkv + (size_t)(t0 + tt) * qkv_stride;
            ks[tt][j][c] = j < nh ? row[koff + (h * nh + j) * DK + c] : row[qoff + h * DK + c];
        }
        __syncthreads();
        {
            const int w = tid / 32, l = tid % 32;
            for (int rr = w; rr < nt * nr; rr += 8) {
                const int tt = rr / nr, j = rr % nr;
                float ss = 0.f;
                for (int c = l; c < DK; c += 32) ss += ks[tt][j][c] * ks[tt][j][c];
                ss = warp_sum32(ss);
                if (l == 0) nrm[tt][j] = j < nh ? rsqrtf(ss + 1e-6f) : rsqrtf(ss + 1e-6f) * rsqrtf((float)DK);
            }
        }
        __syncthreads();
        for (int tt = 0; tt < nt; ++tt) {
            const int t = t0 + tt;
            const float* row = qkv + (size_t)t * qkv_stride;
            const float d = decay[(size_t)t * H + h] + dtb;
            const float sp = d > 20.f ? d : log1pf(__expf(d));
            const float g = __expf(-A * sp);
            for (int i = 0; i < C; ++i) S[i] *= g;
            for (int j = 0; j < nh; ++j) {
                const float* kj = &ks[tt][j][p * C];
                const float kn = nrm[tt][j];
                float dot = 0.f;
                for (int i = 0; i < C; ++i) dot += S[i] * kj[i];
                dot += __shfl_xor(dot, 1, 32);
                dot += __shfl_xor(dot, 2, 32);
                const float vj = row[voff + (h * nh + j) * DV + r];
                const float b = sigm(beta[((size_t)t * H + h) * nh + j]);
                const float ek = b * (vj - dot * kn) * kn;
                for (int i = 0; i < C; ++i) S[i] += ek * kj[i];
            }
            const float* q = &ks[tt][nh][p * C];
            float o = 0.f;
            for (int i = 0; i < C; ++i) o += S[i] * q[i];
            o += __shfl_xor(o, 1, 32);
            o += __shfl_xor(o, 2, 32);
            if (p == 0) out[((size_t)t * H + h) * DV + r] = o * nrm[tt][nh];
            if (snap) {
                float* sn = snap + (((size_t)t * H + h) * DV + r) * DK + p * C;
                for (int i = 0; i < C; ++i) sn[i] = S[i];
            }
        }
    }
    for (int i = 0; i < C; ++i) st[i] = S[i];
}

// ---- the indexer of the sparse attention: which 2048 earlier keys each query reads ----

// The indexer's inputs of one row: `xn` = LayerNorm(x) (weight, bias) for its query projection, and the per-head
// weights `wts` = weights_proj x * scale. One block per row.
extern "C" __global__ void __launch_bounds__(256) nc_ix_prep(float* xn, float* wts, const float* x, const bf16_t* nw,
                                                             const bf16_t* nb, const bf16_t* wp, int n, int nh,
                                                             float scale, float eps) {
    __shared__ float sh[8];
    const float* xr = x + (size_t)blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) s += xr[i];
    const float mean = block_sum_nc<256>(s, sh) / n;
    float v = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) v += (xr[i] - mean) * (xr[i] - mean);
    const float inv = rsqrtf(block_sum_nc<256>(v, sh) / n + eps);
    for (int i = threadIdx.x; i < n; i += 256)
        xn[(size_t)blockIdx.x * n + i] = (xr[i] - mean) * inv * bf2f(nw[i]) + bf2f(nb[i]);
    for (int h = 0; h < nh; ++h) {
        float d = 0.f;
        for (int i = threadIdx.x; i < n; i += 256) d += xr[i] * bf2f(wp[(size_t)h * n + i]);
        d = block_sum_nc<256>(d, sh);
        if (threadIdx.x == 0) wts[(size_t)blockIdx.x * nh + h] = d * scale;
    }
}

// The indexer key of each new row, LayerNorm(k) (weight, bias), appended to the cache at pos0 in fp16: the decode
// score reads every key of the context, so its width is the indexer's bandwidth (#371). One block per row, one
// thread per dimension (128).
typedef _Float16 nc_h8 __attribute__((ext_vector_type(8)));
extern "C" __global__ void __launch_bounds__(128) nc_ix_key(_Float16* cache, const float* k, const bf16_t* nw,
                                                            const bf16_t* nb, int pos0, float eps) {
    constexpr int D = 128;
    __shared__ float sh[4];
    const int t = blockIdx.x, i = threadIdx.x;
    const float v = k[(size_t)t * D + i];
    const float mean = block_sum_nc<D>(v, sh) / D;
    const float c = v - mean;
    const float inv = rsqrtf(block_sum_nc<D>(c * c, sh) / D + eps);
    cache[(size_t)(pos0 + t) * D + i] = (_Float16)(c * inv * bf2f(nw[i]) + bf2f(nb[i]));
}

// score[t, s] = sum_h wts[t, h] * relu(q[t, h] . key[s]) for every key s <= pos0 + t (row stride `stride`). Grid
// (T, keys / 64); a block stages 64 keys in shared memory, one thread per (key, head) pair-dot of 128.
extern "C" __global__ void __launch_bounds__(256) nc_ix_score(float* score, const float* q, const float* wts,
                                                              const _Float16* keys, int nh, int pos0, int stride) {
    constexpr int D = 128, KT = 64;
    __shared__ float qs[4 * D];
    __shared__ _Float16 ks[KT][D + 2];  // a row of 65 words: the 64 keys of a dot fall on distinct banks
    __shared__ float part[4][KT];
    const int t = blockIdx.x, s0 = blockIdx.y * KT, n = pos0 + t + 1;
    if (s0 >= n) return;
    for (int i = threadIdx.x; i < nh * D; i += 256) qs[i] = q[(size_t)t * nh * D + i];
    for (int i = threadIdx.x; i < KT * D / 8; i += 256) {
        const int r = i / (D / 8), c = (i % (D / 8)) * 8;
        nc_h8 v = (nc_h8)(_Float16)0;
        if (s0 + r < n) v = *(const nc_h8*)(keys + (size_t)(s0 + r) * D + c);
        for (int j = 0; j < 8; ++j) ks[r][c + j] = v[j];
    }
    __syncthreads();
    const int kk = threadIdx.x % KT, h = threadIdx.x / KT;  // 4 heads x 64 keys
    if (h < nh) {
        float d = 0.f;
        for (int c = 0; c < D; ++c) d += qs[h * D + c] * (float)ks[kk][c];
        part[h][kk] = fmaxf(d, 0.f) * wts[(size_t)t * nh + h];
    }
    __syncthreads();
    if (threadIdx.x < KT && s0 + threadIdx.x < n) {
        float sc = 0.f;
        for (int hh = 0; hh < nh; ++hh) sc += part[hh][threadIdx.x];
        score[(size_t)t * stride + s0 + threadIdx.x] = sc;
    }
}

// nc_ix_score with 16 query rows resident and `kt` tiles of 32 keys per block: a key is read once per 16 queries
// instead of once per query. Each thread sums one (query, key) pair over c in the same order, and the heads in the
// same order, so the scores are nc_ix_score's bit for bit. nh <= 4.
#define NC_IXQ 16
#define NC_IXK 32
extern "C" __global__ void __launch_bounds__(512) nc_ix_score_t(float* score, const float* q, const float* wts,
                                                                const _Float16* keys, int nh, int pos0, int stride,
                                                                int T, int kt) {
    constexpr int D = 128;
    __shared__ float qs[NC_IXQ * 4 * D];
    __shared__ _Float16 ks[NC_IXK][D + 2];
    __shared__ float ws[NC_IXQ * 4];
    const int tid = threadIdx.x, t0 = blockIdx.y * NC_IXQ;
    const int ql = tid / NC_IXK, kl = tid % NC_IXK, t = t0 + ql;
    const int nmax = pos0 + min(t0 + NC_IXQ, T);  // keys of the tile's last row
    const int k0 = blockIdx.x * kt * NC_IXK;
    if (k0 >= nmax) return;
    for (int i = tid; i < NC_IXQ * nh * D; i += 512) {
        const int r = i / (nh * D);
        qs[r * 4 * D + i % (nh * D)] = t0 + r < T ? q[(size_t)(t0 + r) * nh * D + i % (nh * D)] : 0.f;
    }
    for (int i = tid; i < NC_IXQ * nh; i += 512) {
        const int r = i / nh;
        ws[r * 4 + i % nh] = t0 + r < T ? wts[(size_t)(t0 + r) * nh + i % nh] : 0.f;
    }
    const int n = t < T ? pos0 + t + 1 : 0;
    const float* qr = qs + ql * 4 * D;
    for (int s0 = k0; s0 < min(nmax, k0 + kt * NC_IXK); s0 += NC_IXK) {
        __syncthreads();
        for (int i = tid; i < NC_IXK * D / 8; i += 512) {
            const int r = i / (D / 8), c = (i % (D / 8)) * 8;
            nc_h8 v = (nc_h8)(_Float16)0;
            if (s0 + r < nmax) v = *(const nc_h8*)(keys + (size_t)(s0 + r) * D + c);
            for (int j = 0; j < 8; ++j) ks[r][c + j] = v[j];
        }
        __syncthreads();
        const int s = s0 + kl;
        if (s >= n) continue;
        // nc_ix_score's arithmetic: the dot as fmas, the weighted product rounded before the head sum (it goes
        // through LDS there), so no contraction here
        {
#pragma clang fp contract(off)
            float sc = 0.f;
            for (int h = 0; h < nh; ++h) {
                float d = 0.f;
                for (int c = 0; c < D; ++c) d = __builtin_fmaf(qr[h * D + c], (float)ks[kl][c], d);
                const float p = fmaxf(d, 0.f) * ws[ql * 4 + h];
                sc = sc + p;
            }
            score[(size_t)t * stride + s] = sc;
        }
    }
}

__device__ __forceinline__ uint32_t ord_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// sel[t] = the `topk` keys of the highest score among s <= pos0 + t, in key order (ties to the earlier key), or all of
// them and -1 after when there are no more than `topk`. One block per row: a radix select of the threshold, 8 bits a
// pass, then an ordered compaction.
extern "C" __global__ void __launch_bounds__(1024) nc_ix_topk(int* sel, const float* score, int pos0, int stride,
                                                              int topk) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix, s_need;
    __shared__ uint32_t wsum[32];
    __shared__ uint32_t s_base, s_eqbase;
    const int t = blockIdx.x, n = pos0 + t + 1, tid = threadIdx.x;
    const float* row = score + (size_t)t * stride;
    int* out = sel + (size_t)t * topk;
    if (n <= topk) {
        for (int j = tid; j < topk; j += 1024) out[j] = j < n ? j : -1;
        return;
    }
    if (tid == 0) {
        s_prefix = 0;
        s_need = topk;
    }
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += 1024) hist[i] = 0;
        __syncthreads();
        const uint32_t prefix = s_prefix;
        const uint32_t hi_mask = shift == 24 ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (int s = tid; s < n; s += 1024) {
            const uint32_t k = ord_key(row[s]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t need = s_need, acc = 0;
            int b = 255;
            for (; b > 0; --b) {
                if (acc + hist[b] >= need) break;
                acc += hist[b];
            }
            s_need = need - acc;
            s_prefix = prefix | ((uint32_t)b << shift);
        }
        __syncthreads();
    }
    // Keys above the threshold all go in; of those equal to it, the first `need`.
    const uint32_t thr = s_prefix, need = s_need;
    if (tid == 0) {
        s_base = 0;
        s_eqbase = 0;
    }
    __syncthreads();
    const int lane = tid % 32, w = tid / 32;
    for (int c0 = 0; c0 < n; c0 += 1024) {
        const int s = c0 + tid;
        const uint32_t k = s < n ? ord_key(row[s]) : 0u;
        const bool gt = s < n && k > thr, eq = s < n && k == thr;
        // one scan of two counters packed in 16 + 16 bits (a chunk holds at most 1024 of each)
        const uint32_t v = (gt ? 1u : 0u) | (eq ? 0x10000u : 0u);
        uint32_t x = v;
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t y = __shfl_up(x, o, 32);
            if (lane >= o) x += y;
        }
        if (lane == 31) wsum[w] = x;
        __syncthreads();
        if (w == 0) {
            uint32_t y = wsum[lane];
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t z = __shfl_up(y, o, 32);
                if (lane >= o) y += z;
            }
            wsum[lane] = y;
        }
        __syncthreads();
        const uint32_t incl = x + (w > 0 ? wsum[w - 1] : 0u), excl = incl - v, tot = wsum[31];
        const uint32_t base = s_base, eqbase = s_eqbase;
        const uint32_t eq_rank = eqbase + (excl >> 16);
        // the slot: earlier "greater" keys plus the earlier "equal" keys that were taken
        const uint32_t eq_taken_before = min(eq_rank, need);
        const uint32_t gt_before = base + (excl & 0xFFFFu);
        if (gt) out[gt_before + eq_taken_before] = s;
        if (eq && eq_rank < need) out[gt_before + eq_rank] = s;
        __syncthreads();
        if (tid == 0) {
            s_base = base + (tot & 0xFFFFu);
            s_eqbase = eqbase + (tot >> 16);
        }
        __syncthreads();
    }
}

// nc_ix_topk over many blocks for the few rows of a step or a verify, where one block a row leaves the other CUs idle
// (#371). Same result, bit for bit: the same radix select of the threshold (8 bits a pass, every block adding its
// slice to the row's histogram, the last block to finish picking the bucket) and the same ordered compaction, each
// block placing its slice after the counts of the earlier ones. `ws` holds per row NC_TKW words: the histogram, the
// prefix and the count still needed, the finished-block counter and the (greater, equal) counts of every block; the
// passes leave the histogram and the counter at zero for the next call.
#define NC_TKB 256
#define NC_TKW (256 + 4 + 2 * NC_TKB)
extern "C" __global__ void __launch_bounds__(256) nc_ix_topk_hist(uint32_t* ws, const float* score, int pos0,
                                                                   int stride, int topk, int shift, int span) {
    __shared__ uint32_t hist[256];
    __shared__ bool last;
    const int t = blockIdx.y, b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x;
    const int n = pos0 + t + 1;
    if (n <= topk) return;
    uint32_t* w = ws + (size_t)t * NC_TKW;
    const float* row = score + (size_t)t * stride;
    const uint32_t prefix = shift == 24 ? 0u : w[256];
    const uint32_t hi_mask = shift == 24 ? 0u : (0xFFFFFFFFu << (shift + 8));
    hist[tid] = 0;
    __syncthreads();
    const int lo = b * span, hi = min(n, lo + span);
    for (int s = lo + tid; s < hi; s += 256) {
        const uint32_t k = ord_key(row[s]);
        if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], 1u);
    }
    __syncthreads();
    if (hist[tid]) atomicAdd(&w[tid], hist[tid]);
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(&w[258], 1u) == (uint32_t)nb - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid == 0) {
        uint32_t need = shift == 24 ? (uint32_t)topk : w[257], acc = 0;
        int bk = 255;
        for (; bk > 0; --bk) {
            const uint32_t h = atomicAdd(&w[bk], 0u);
            if (acc + h >= need) break;
            acc += h;
        }
        w[257] = need - acc;
        w[256] = prefix | ((uint32_t)bk << shift);
        w[258] = 0;
    }
    __syncthreads();
    w[tid] = 0;
}

// The (greater, equal) counts of each block's slice against the row's threshold.
extern "C" __global__ void __launch_bounds__(256) nc_ix_topk_count(uint32_t* ws, const float* score, int pos0,
                                                                    int stride, int topk, int span) {
    __shared__ uint32_t red[8];
    const int t = blockIdx.y, b = blockIdx.x, tid = threadIdx.x;
    const int n = pos0 + t + 1;
    if (n <= topk) return;
    uint32_t* w = ws + (size_t)t * NC_TKW;
    const float* row = score + (size_t)t * stride;
    const uint32_t thr = w[256];
    const int lo = b * span, hi = min(n, lo + span);
    uint32_t c = 0;
    for (int s = lo + tid; s < hi; s += 256) {
        const uint32_t k = ord_key(row[s]);
        c += (k > thr ? 1u : 0u) | (k == thr ? 0x10000u : 0u);
    }
    // a slice holds at most 65535 keys of each kind (span is bounded by the caller)
    for (int o = 16; o > 0; o >>= 1) c += __shfl_xor(c, o, 32);
    if (tid % 32 == 0) red[tid / 32] = c;
    __syncthreads();
    if (tid == 0) {
        uint32_t tot = 0;
        for (int i = 0; i < 8; ++i) tot += red[i];
        w[260 + 2 * b] = tot & 0xFFFFu;
        w[260 + 2 * b + 1] = tot >> 16;
    }
}

// The ordered compaction: a block starts after the greater and equal keys of the earlier blocks.
extern "C" __global__ void __launch_bounds__(256) nc_ix_topk_write(int* sel, const uint32_t* ws, const float* score,
                                                                    int pos0, int stride, int topk, int span) {
    __shared__ uint32_t wsum[8];
    __shared__ uint32_t s_base, s_eqbase;
    const int t = blockIdx.y, b = blockIdx.x, tid = threadIdx.x;
    const int n = pos0 + t + 1;
    int* out = sel + (size_t)t * topk;
    if (n <= topk) {
        if (b == 0)
            for (int j = tid; j < topk; j += 256) out[j] = j < n ? j : -1;
        return;
    }
    const uint32_t* w = ws + (size_t)t * NC_TKW;
    const uint32_t thr = w[256], need = w[257];
    if (tid == 0) {
        uint32_t g = 0, e = 0;
        for (int i = 0; i < b; ++i) {
            g += w[260 + 2 * i];
            e += w[260 + 2 * i + 1];
        }
        s_base = g;
        s_eqbase = e;
    }
    __syncthreads();
    const int lane = tid % 32, wv = tid / 32;
    const int lo = b * span, hi = min(n, lo + span);
    for (int c0 = lo; c0 < hi; c0 += 256) {
        const int s = c0 + tid;
        const uint32_t k = s < hi ? ord_key(score[(size_t)t * stride + s]) : 0u;
        const bool gt = s < hi && k > thr, eq = s < hi && k == thr;
        const uint32_t v = (gt ? 1u : 0u) | (eq ? 0x10000u : 0u);
        uint32_t x = v;
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t y = __shfl_up(x, o, 32);
            if (lane >= o) x += y;
        }
        if (lane == 31) wsum[wv] = x;
        __syncthreads();
        if (wv == 0) {
            uint32_t y = lane < 8 ? wsum[lane] : 0u;
            for (int o = 1; o < 8; o <<= 1) {
                const uint32_t z = __shfl_up(y, o, 32);
                if (lane >= o) y += z;
            }
            if (lane < 8) wsum[lane] = y;
        }
        __syncthreads();
        const uint32_t incl = x + (wv > 0 ? wsum[wv - 1] : 0u), excl = incl - v, tot = wsum[7];
        const uint32_t base = s_base, eqbase = s_eqbase;
        const uint32_t eq_rank = eqbase + (excl >> 16);
        const uint32_t gt_before = base + (excl & 0xFFFFu);
        if (gt) out[gt_before + min(eq_rank, need)] = s;
        if (eq && eq_rank < need) out[gt_before + eq_rank] = s;
        __syncthreads();
        if (tid == 0) {
            s_base = base + (tot & 0xFFFFu);
            s_eqbase = eqbase + (tot >> 16);
        }
        __syncthreads();
    }
}

// ---- routed experts without the host: routing, every (token, slot) in one launch, an ordered combine ----

// The router of one token: sigmoid scores, the `topk` best of score + bias (ties to the lower expert), and their
// weights score / sum * scale. One block per token.
extern "C" __global__ void __launch_bounds__(256) nc_route(int* ids, float* wts, const float* logits,
                                                           const float* bias, int E, int topk, float scale) {
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ float picked[32];
    __shared__ int pid[32];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid % 32, w = tid / 32;
    const float* lr = logits + (size_t)t * E;
    constexpr int PER = 4;  // E <= 1024
    float sc[PER], key[PER];
    for (int j = 0; j < PER; ++j) {
        const int e = tid + j * 256;
        sc[j] = e < E ? 1.f / (1.f + __expf(-lr[e])) : 0.f;
        key[j] = e < E ? sc[j] + bias[e] : -INFINITY;
    }
    for (int k = 0; k < topk; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int j = 0; j < PER; ++j) {
            const int e = tid + j * 256;
            if (key[j] > bv || (key[j] == bv && e < bi)) {
                bv = key[j];
                bi = e;
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 32);
            const int oi = __shfl_xor(bi, o, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sv[w] = bv;
            si[w] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float v = sv[0];
            int i = si[0];
            for (int x = 1; x < 8; ++x)
                if (sv[x] > v || (sv[x] == v && si[x] < i)) {
                    v = sv[x];
                    i = si[x];
                }
            pid[k] = i;
        }
        __syncthreads();
        const int win = pid[k];
        for (int j = 0; j < PER; ++j)
            if (tid + j * 256 == win) {
                picked[k] = sc[j];
                key[j] = -INFINITY;
            }
        __syncthreads();
    }
    if (tid == 0) {
        float sum = 0.f;
        for (int k = 0; k < topk; ++k) sum += picked[k];
        for (int k = 0; k < topk; ++k) {
            ids[t * topk + k] = pid[k];
            wts[t * topk + k] = picked[k] / sum * scale;
        }
    }
}

typedef _Float16 nc_h2 __attribute__((ext_vector_type(2)));

// Bytes k of a word of e2m1 codes as two fp16 scaled by 2^-14: the code's three magnitude bits land on the fp16
// exponent and top mantissa bit (code 1 is a subnormal), so the dot needs no table (#359).
__device__ __forceinline__ nc_h2 mx4_h2(uint32_t v, int k) {
    const uint32_t u = v >> (8 * k);
    const uint32_t h = ((u & 7u) << 9) | ((u & 8u) << 12) | ((u & 0x70u) << 21) | ((u & 0x80u) << 24);
    return __builtin_bit_cast(nc_h2, h);
}

// The weights of an expert band (#382): W 4 is the release's MXFP4 (`q` [E, N, K/2] e2m1 pairs, `s` [E, N, K/32] e8m0),
// W 3 and 2 are MLS3 and MLS2 (`q` [E, N, K*W/8] LSB-first codes, `s` [E, N, K/128] fp16) read on rotated inputs.
// A band holds the experts e_lo .. e_hi - 1, expert e_lo first; pairs on other experts are left to their band.
template <int W>
struct NcBand {
    static constexpr size_t row_bytes(int K) { return W == 4 ? (size_t)K / 2 : (size_t)K * W / 8; }
};

// MLS levels as fp16: MLS3 is the code - 4, MLS2 the code - 1.5 (the e2m1 grid -1.5, -0.5, 0.5, 1.5); both exact.
__device__ __forceinline__ _Float16 mls_level(uint32_t c, int w) {
    return w == 3 ? (_Float16)((int)c - 4) : (_Float16)((float)c - 1.5f);
}

// The routed projection of every slot r = token * topk + k with expert ids[r]: mode 1 reads x[r / topk] and stores the
// clamped squared ReLU (the up projection), mode 3 reads x[r] and stores wts[r] * value (the down projection). x is
// staged in LDS as fp16, each wave on 4 rows: 32 rows of one expert a block. The first pair on an expert computes
// every pair on it, so a verify reads each expert once; a pair's sums do not depend on the others, so a verify row is
// the single-row step bit for bit (#359). K <= 4096, at most 16 pairs on an expert.
#define NC_XS 2
template <int W>
__device__ __forceinline__ void nc_slots_h(float* out, const float* x, const int* ids, const float* wts,
                                           const uint8_t* q, const void* s, int R, int N, int K, int mode, float clamp,
                                           int topk, int e_lo, int e_hi) {
    __shared__ nc_h2 xs[NC_XS][2048];
    __shared__ int pairs[16];
    __shared__ int npairs;
    const int r = blockIdx.y;
    const int ex = ids[r];
    if (ex < e_lo || ex >= e_hi) return;
    if (threadIdx.x == 0) {
        int c = 0;
        for (int i = 0; i < R && c >= 0; ++i)
            if (ids[i] == ex) c = i < r ? -1 : (pairs[c] = i, c + 1);
        npairs = c < 0 ? 0 : c;
    }
    __syncthreads();
    const int cnt = npairs;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const size_t e = ex - e_lo, rb = NcBand<W>::row_bytes(K);
    for (int c0 = 0; c0 < cnt; c0 += NC_XS) {
        const int m = min(NC_XS, cnt - c0);
        __syncthreads();
        for (int j = 0; j < m; ++j) {
            const int p = pairs[c0 + j];
            const float* xr = x + (size_t)(mode == 1 ? p / topk : p) * K;
            for (int i = threadIdx.x; i < K / 2; i += 256) {
                const float2 v = ((const float2*)xr)[i];
                xs[j][i] = nc_h2{(_Float16)v.x, (_Float16)v.y};
            }
        }
        __syncthreads();
        for (int jn = 0; jn < 4; ++jn) {
            const int n = blockIdx.x * 32 + warp * 4 + jn;
            if (n >= N) break;
            const uint8_t* qn = q + (e * N + n) * rb;
            float acc[NC_XS] = {};
            // 32 weights a lane a step
            for (int g = lane; g < K / 32; g += 32) {
                float sc;
                nc_h2 wv[16];
                if constexpr (W == 4) {
                    sc = __uint_as_float(((uint32_t)((const uint8_t*)s)[(e * N + n) * (K / 32) + g]) << 23) * 16384.f;
                    const uint4 qv = *(const uint4*)(qn + g * 16);
                    const uint32_t wq[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int k = 0; k < 4; ++k) wv[4 * i + k] = mx4_h2(wq[i], k);
                } else {
                    sc = __half2float(((const __half*)s)[(e * N + n) * (K / 128) + g / 4]);
                    uint32_t wq[4] = {0, 0, 0, 0};
                    const uint32_t* qp = (const uint32_t*)(qn + g * 4 * W);
#pragma unroll
                    for (int i = 0; i < W; ++i) wq[i] = qp[i];
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        uint32_t c0v, c1v;
                        if constexpr (W == 3) {
                            const int b0 = 6 * i, b1 = 6 * i + 3;
                            c0v = __funnelshift_r(wq[b0 >> 5], (b0 >> 5) < 2 ? wq[(b0 >> 5) + 1] : 0u, b0 & 31) & 7u;
                            c1v = __funnelshift_r(wq[b1 >> 5], (b1 >> 5) < 2 ? wq[(b1 >> 5) + 1] : 0u, b1 & 31) & 7u;
                        } else {
                            c0v = (wq[i >> 3] >> (4 * (i & 7))) & 3u;
                            c1v = (wq[i >> 3] >> (4 * (i & 7) + 2)) & 3u;
                        }
                        wv[i] = nc_h2{mls_level(c0v, W), mls_level(c1v, W)};
                    }
                }
#pragma unroll
                for (int j = 0; j < NC_XS; ++j) {
                    if (j >= m) break;
                    const nc_h2* xb = xs[j] + g * 16;
                    float part = 0.f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) part = nc_fdot2(wv[i], xb[i], part);
                    acc[j] += part * sc;
                }
            }
#pragma unroll
            for (int j = 0; j < NC_XS; ++j) {
                if (j >= m) break;
                const float a = warp_sum32(acc[j]);
                if (lane) continue;
                const int p = pairs[c0 + j];
                if (mode == 1) {
                    const float c = clamp * tanhf(a / clamp);
                    const float v = c > 0.f ? c : 0.f;
                    out[(size_t)p * N + n] = v * v;
                } else {
                    out[(size_t)p * N + n] = wts[p] * a;
                }
            }
        }
    }
}

#define NC_SLOTS(name, W)                                                                                            \
    extern "C" __global__ void __launch_bounds__(256)                                                                 \
        name(float* out, const float* x, const int* ids, const float* wts, const uint8_t* q, const void* s, int R,  \
             int N, int K, int mode, float clamp, int topk, int e_lo, int e_hi) {                                     \
        nc_slots_h<W>(out, x, ids, wts, q, s, R, N, K, mode, clamp, topk, e_lo, e_hi);                                \
    }
NC_SLOTS(nc_mx4_slots_h, 4)
NC_SLOTS(nc_mls3_slots_h, 3)
NC_SLOTS(nc_mls2_slots_h, 2)

// Randomized Hadamard on the 128-wide blocks of the rows an MLS band reads (#382), in place: a row r is rotated when
// its expert is at least e_from, ids[r] for rows in slot order, or when r >= offs[e_from] for rows sorted by expert
// (ids null). Grid (K / 128, R), block 128.
template <typename E>
__device__ __forceinline__ void nc_rot_rows_t(E* x, const int8_t* signs, int K, const int* ids, const int* offs,
                                              int e_from) {
    const int r = blockIdx.y;
    if (ids ? ids[r] < e_from : r < offs[e_from]) return;
    __shared__ float sh[128];
    const int i = threadIdx.x;
    E* row = x + (size_t)r * K + blockIdx.x * 128;
    sh[i] = (float)row[i] * (float)signs[i];
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1) {
        const int j = i ^ h;
        const float a = sh[i], b = sh[j];
        __syncthreads();
        sh[i] = (i & h) ? b - a : a + b;
        __syncthreads();
    }
    row[i] = (E)(sh[i] * 0.08838834764831845f);
}
extern "C" __global__ void __launch_bounds__(128) nc_rot_rows(float* x, const int8_t* signs, int K, const int* ids,
                                                              const int* offs, int e_from) {
    nc_rot_rows_t(x, signs, K, ids, offs, e_from);
}
extern "C" __global__ void __launch_bounds__(128) nc_rot_rows_h(_Float16* x, const int8_t* signs, int K, const int* ids,
                                                                const int* offs, int e_from) {
    nc_rot_rows_t(x, signs, K, ids, offs, e_from);
}

// The (token, slot) pairs by their sorted position in fp16: xg[r] = x[perm[r] / slots], as `moe_gather_f32`.
extern "C" __global__ void __launch_bounds__(256) nc_gather_h(_Float16* xg, const float* x, const int* perm, int slots,
                                                              int P, int K) {
    const int r = blockIdx.x, t = perm[r] / slots;
    for (int k = threadIdx.x; k < K; k += 256) xg[(size_t)r * K + k] = (_Float16)x[(size_t)t * K + k];
}

// The grouped MoE of a target without matrix cores (gfx90c, #382): the (token, slot) pairs sorted by expert
// (`moe_sort` tiles of NC_GT_ROWS), one block per tile and 512 output rows, two rows a thread, both in one packed
// fp16 FMA. Every lane multiplies the same activations [rows, K] fp16, so they come through the scalar cache into
// SGPRs: no LDS, no barrier, and few enough VGPRs for several waves a SIMD to hide the weight reads. The levels are
// exact in fp16; NC_GK products (32 of MXFP4, a scale's worth) are summed in fp16, then scaled and added in fp32.
// mode 1 stores the clamped squared ReLU in fp16, mode 0 the fp32 value; rows of `out` are the sorted rows. One band
// of experts a launch (NcBand).
#define NC_GT_ROWS 16
#define NC_GK 64
typedef _Float16 nc_p2 __attribute__((ext_vector_type(2)));
typedef _Float16 nc_p8 __attribute__((ext_vector_type(8)));
typedef const __attribute__((address_space(4))) nc_p8* nc_sptr;  // constant space: a uniform read is an s_load

// Level kk of two rows as a fp16 pair. Every level of the three formats has a zero low byte in fp16, so the high
// bytes come out of one byte permute over an eight-entry table.
template <int W>
__device__ __forceinline__ nc_p2 nc_level2(const uint32_t* wa, const uint32_t* wb, int kk) {
    uint32_t a, b, lo, hi = 0u, sign = 0u;
    if constexpr (W == 4) {
        a = (wa[kk / 8] >> (4 * (kk % 8))) & 15u, b = (wb[kk / 8] >> (4 * (kk % 8))) & 15u;
        lo = 0x3E3C3800u, hi = 0x46444240u;
    } else if constexpr (W == 3) {
        const int bit = 3 * kk, i = bit >> 5, sh = bit & 31;
        a = __funnelshift_r(wa[i], i < 5 ? wa[i + 1] : 0u, sh) & 7u;
        b = __funnelshift_r(wb[i], i < 5 ? wb[i + 1] : 0u, sh) & 7u;
        lo = 0xBCC0C2C4u, hi = 0x42403C00u;
    } else {
        a = (wa[kk / 16] >> (2 * (kk % 16))) & 3u, b = (wb[kk / 16] >> (2 * (kk % 16))) & 3u;
        lo = 0x3E38B8BEu;
    }
    uint32_t c = a | (b << 16);
    if constexpr (W == 4) sign = (c & 0x00080008u) << 12, c &= 0x00070007u;
    const uint32_t v = __builtin_amdgcn_perm(hi, lo, (c << 8) | 0x000C000Cu) | sign;
    return __builtin_bit_cast(nc_p2, v);
}

template <int W, int R>
__device__ __forceinline__ void nc_moe_rows(float* out, const _Float16* xg, const uint8_t* q, const void* s, size_t eb,
                                            int r0, int rows, int N, int K, int mode, float clamp) {
    constexpr int KS = W == 4 ? 32 : NC_GK;  // products a partial sum
    const size_t rb = NcBand<W>::row_bytes(K);
    const int n0 = blockIdx.y * 512 + threadIdx.x * 2;
    float acc[2][R];
#pragma unroll
    for (int a = 0; a < R; ++a) acc[0][a] = acc[1][a] = 0.f;
    for (int k0 = 0; k0 < K; k0 += NC_GK) {
        // the NC_GK weights of this step: 8 words of MXFP4, 6 of MLS3, 4 of MLS2
        uint32_t w[2][8];
        float sc[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int n = min(n0 + r, N - 1);
            const uint8_t* qn = q + (eb * N + n) * rb + (size_t)k0 * W / 8;
            if constexpr (W == 4) {
                const uint4 w0 = *(const uint4*)qn, w1 = *(const uint4*)(qn + 16);
                w[r][0] = w0.x, w[r][1] = w0.y, w[r][2] = w0.z, w[r][3] = w0.w;
                w[r][4] = w1.x, w[r][5] = w1.y, w[r][6] = w1.z, w[r][7] = w1.w;
                const uint8_t* sn = (const uint8_t*)s + (eb * N + n) * (K / 32) + k0 / 32;
                sc[r][0] = __uint_as_float(((uint32_t)sn[0]) << 23);
                sc[r][1] = __uint_as_float(((uint32_t)sn[1]) << 23);
            } else {
#pragma unroll
                for (int i = 0; i < 2 * W; i += 2) {
                    const uint2 v = *(const uint2*)(qn + 4 * i);
                    w[r][i] = v.x, w[r][i + 1] = v.y;
                }
                sc[r][0] = sc[r][1] = __half2float(((const __half*)s)[(eb * N + n) * (K / 128) + k0 / 128]);
            }
        }
#pragma unroll
        for (int ks = 0; ks < NC_GK; ks += KS) {
            nc_p2 h[R];
#pragma unroll
            for (int a = 0; a < R; ++a) h[a] = (nc_p2)(_Float16)0;
#pragma unroll
            for (int k8 = ks; k8 < ks + KS; k8 += 8) {
                nc_p8 x[R];
                // The empty asms keep the reads of a step after the FMAs of the one before, and the addresses a
                // chain: hoisted together they do not fit the SGPRs and spill.
                const char* p = (const char*)(xg + (size_t)r0 * K + k0 + k8);
                __asm__ volatile("" : "+s"(p), "+v"(h[0]));
#pragma unroll
                for (int a = 0; a < R; ++a) {
                    x[a] = *(nc_sptr)p;
                    p += a < rows - 1 ? (size_t)K * 2 : 0;
                    __asm__("" : "+s"(p));
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const nc_p2 wv = nc_level2<W>(w[0], w[1], k8 + j);
#pragma unroll
                    for (int a = 0; a < R; ++a) h[a] = (nc_p2)x[a][j] * wv + h[a];
                }
            }
#pragma unroll
            for (int a = 0; a < R; ++a) {
                acc[0][a] = fmaf((float)h[a].x, sc[0][ks / 32], acc[0][a]);
                acc[1][a] = fmaf((float)h[a].y, sc[1][ks / 32], acc[1][a]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int n = n0 + r;
        if (n >= N) break;
#pragma unroll
        for (int a = 0; a < R; ++a) {
            if (a >= rows) break;
            const size_t i = (size_t)(r0 + a) * N + n;
            const float v = acc[r][a];
            if (mode == 1) {
                const float c = clamp * tanhf(v / clamp);
                const float rl = c > 0.f ? c : 0.f;
                ((_Float16*)out)[i] = (_Float16)(rl * rl);
            } else {
                out[i] = v;
            }
        }
    }
}

template <int W>
__device__ __forceinline__ void nc_moe_simd(float* out, const _Float16* xg, const uint8_t* q, const void* s,
                                            const int* offs, const int2* tiles, const int* ntiles, int N, int K,
                                            int mode, float clamp, int e_lo, int e_hi) {
    typedef const __attribute__((address_space(4))) int* sint;
    const int tile = blockIdx.x;
    if (tile >= *(sint)ntiles) return;
    const int e = ((sint)tiles)[2 * tile], r0 = ((sint)offs)[e] + ((sint)tiles)[2 * tile + 1];
    if (e < e_lo || e >= e_hi) return;
    const int rows = min(NC_GT_ROWS, ((sint)offs)[e + 1] - r0);
    if (rows <= 0) return;
    // the last tile of an expert is a partial one: it pays for the rows it has
    if (rows > 8)
        nc_moe_rows<W, 16>(out, xg, q, s, e - e_lo, r0, rows, N, K, mode, clamp);
    else if (rows > 4)
        nc_moe_rows<W, 8>(out, xg, q, s, e - e_lo, r0, rows, N, K, mode, clamp);
    else
        nc_moe_rows<W, 4>(out, xg, q, s, e - e_lo, r0, rows, N, K, mode, clamp);
}

#define NC_MOE_SIMD(name, W)                                                                                         \
    extern "C" __global__ void __launch_bounds__(256)                                                                 \
        name(float* out, const _Float16* xg, const uint8_t* q, const void* s, const int* offs, const int2* tiles,       \
             const int* ntiles, int N, int K, int mode, float clamp, int e_lo, int e_hi) {                            \
        nc_moe_simd<W>(out, xg, q, s, offs, tiles, ntiles, N, K, mode, clamp, e_lo, e_hi);                            \
    }
NC_MOE_SIMD(nc_moe_mx4_simd, 4)
NC_MOE_SIMD(nc_moe_mls3_simd, 3)
NC_MOE_SIMD(nc_moe_mls2_simd, 2)

// out[t] = sum over k of slots[t * topk + k], in slot order.
extern "C" __global__ void __launch_bounds__(256) nc_slot_sum(float* out, const float* slots, int T, int N, int topk) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)T * N) return;
    const size_t t = i / N, n = i % N;
    float a = 0.f;
    for (int k = 0; k < topk; ++k) a += slots[(t * topk + k) * N + n];
    out[i] = a;
}

// int8 per 128-wide group, no rotation (the MXFP4 experts are stored as released): one wave per (row, group), xsc
// [rows, K / 128].
extern "C" __global__ void __launch_bounds__(32) nc_quant_i8_g(int8_t* q, float* xsc, const float* x) {
    const size_t base = (size_t)blockIdx.x * 128;
    const int lane = threadIdx.x;
    const float4 v = *(const float4*)(x + base + 4 * lane);
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
    const float sc = m > 0.f ? m / 127.f : 1.f;
    char4 o = {(char)__float2int_rn(v.x / sc), (char)__float2int_rn(v.y / sc), (char)__float2int_rn(v.z / sc),
               (char)__float2int_rn(v.w / sc)};
    *(char4*)(q + base + 4 * lane) = o;
    if (lane == 0) xsc[blockIdx.x] = sc;
}

// The clamped squared ReLU of the expert hidden rows, written as fp16 for the second projection's grouped GEMM: one
// pass, the fp32 rows are read once and never written back (#371).
extern "C" __global__ void __launch_bounds__(256) nc_relu2_half(_Float16* y, const float* x, float clamp, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float c = clamp * tanhf(x[i] / clamp);
    const float r = c > 0.f ? c : 0.f;
    // the square stays an fp32 value before the cast, as when the two kernels ran apart: the golden is bit-exact
    float v = r * r;
    __asm__ volatile("" : "+v"(v));
    y[i] = (_Float16)v;
}

// ---- the MTP head ----

// out[t] = [a[t] | b[t]], rows of n each: the input of the MTP's projection.
extern "C" __global__ void __launch_bounds__(256) nc_cat2(float* out, const float* a, const float* b, int T, int n) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)T * 2 * n) return;
    const size_t t = i / (2 * n), c = i % (2 * n);
    out[i] = c < (size_t)n ? a[t * n + c] : b[t * n + c - n];
}

// y += a over n values: the MTP layer's single residual stream.
extern "C" __global__ void __launch_bounds__(256) nc_add(float* y, const float* a, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] += a[i];
}

// ---- Vision tower (#359): a Pixtral-style encoder, its 2x2 patch merge and the adapter into the text width. ----

// The 2D rotary embedding in place on x [P, H, D] (q or k), the pairs (2i, 2i + 1) as complex numbers: pair i < D/4
// turns by the patch row times theta^(-4i/D), pair i >= D/4 by its column times theta^(-(4(i - D/4) + 2)/D), the
// even and odd frequencies of the 1D table. One thread per pair; patches in raster order over a grid `gw` wide.
extern "C" __global__ void __launch_bounds__(64) nc_vis_rope(float* x, int H, int D, int gw, float theta) {
    const int p = blockIdx.x, h = blockIdx.y, i = threadIdx.x, q = D / 4;
    if (i >= D / 2) return;
    float* r = x + ((size_t)p * H + h) * D;
    const int f = i < q ? 2 * i : 2 * (i - q) + 1;
    const float pos = (float)(i < q ? p / gw : p % gw);
    const float a = pos * powf(theta, -2.f * (float)f / (float)D);
    float s, c;
    sincosf(a, &s, &c);
    const float x0 = r[2 * i], x1 = r[2 * i + 1];
    r[2 * i] = x0 * c - x1 * s;
    r[2 * i + 1] = x0 * s + x1 * c;
}

// Bidirectional attention of one image: out [P, H, D] from q, k, v [P, H, D], D = 128. One block per (patch, head),
// the eight warps splitting the keys with an online softmax each, the partials merged at the end.
extern "C" __global__ void __launch_bounds__(256) nc_vis_attn(float* out, const float* q, const float* k,
                                                              const float* v, int P, int H, float scale) {
    constexpr int D = 128;
    __shared__ float s_m[8], s_l[8];
    __shared__ float s_acc[8][D];
    const int p = blockIdx.x, h = blockIdx.y;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const float4 qv4 = *(const float4*)(q + ((size_t)p * H + h) * D + lane * 4);
    const float qv[4] = {qv4.x * scale, qv4.y * scale, qv4.z * scale, qv4.w * scale};
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    float m = -INFINITY, l = 0.f;
    for (int j = warp; j < P; j += 8) {
        const float4 k4 = *(const float4*)(k + ((size_t)j * H + h) * D + lane * 4);
        const float s = warp_sum32(qv[0] * k4.x + qv[1] * k4.y + qv[2] * k4.z + qv[3] * k4.w);
        const float mn = fmaxf(m, s), c = __expf(m - mn), pr = __expf(s - mn);
        l = l * c + pr;
        const float4 v4 = *(const float4*)(v + ((size_t)j * H + h) * D + lane * 4);
        acc[0] = acc[0] * c + pr * v4.x;
        acc[1] = acc[1] * c + pr * v4.y;
        acc[2] = acc[2] * c + pr * v4.z;
        acc[3] = acc[3] * c + pr * v4.w;
        m = mn;
    }
    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
    for (int i = 0; i < 4; ++i) s_acc[warp][lane * 4 + i] = acc[i];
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

// The 2x2 merge as torch's unfold lays it out: merged patch (i, j) of a grid gh x gw is
// [x(2i,2j)[c], x(2i,2j+1)[c], x(2i+1,2j)[c], x(2i+1,2j+1)[c]] for c = 0..C-1, channel-major. One block per merged
// patch.
extern "C" __global__ void __launch_bounds__(256) nc_vis_merge(float* out, const float* x, int gw, int C) {
    const int m = blockIdx.x, mw = gw / 2;
    const int i = m / mw, j = m % mw;
    float* o = out + (size_t)m * C * 4;
    for (int e = threadIdx.x; e < C * 4; e += 256) {
        const int c = e / 4, kk = e % 4;
        o[e] = x[((size_t)(2 * i + kk / 2) * gw + 2 * j + kk % 2) * C + c];
    }
}

// GELU, tanh approximation, in place.
extern "C" __global__ void __launch_bounds__(256) nc_gelu_tanh(float* x, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    x[i] = 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
}

// The image's prompt rows: merged row r is its `cols` embeddings then the embedding of the break token, the last row
// ends with the end token instead. out [rows * (cols + 1), n]; one block per output row.
extern "C" __global__ void __launch_bounds__(256) nc_vis_layout(float* out, const float* img, const bf16_t* embed,
                                                                int cols, int rows, int n, int brk, int end) {
    const int o = blockIdx.x, r = o / (cols + 1), c = o % (cols + 1);
    float* dst = out + (size_t)o * n;
    if (c < cols) {
        const float* s = img + ((size_t)r * cols + c) * n;
        for (int e = threadIdx.x; e < n; e += 256) dst[e] = s[e];
    } else {
        const bf16_t* s = embed + (size_t)(r == rows - 1 ? end : brk) * n;
        for (int e = threadIdx.x; e < n; e += 256) dst[e] = __uint_as_float(((uint32_t)s[e]) << 16);
    }
}

#if __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32)
typedef _Float16 nc_h16 __attribute__((ext_vector_type(16)));
typedef float nc_f8 __attribute__((ext_vector_type(8)));

// nc_ix_score_t on fp16 WMMA for 4 index heads: the 16 rows of a fragment are 4 queries x 4 heads, so a key's dot with
// every head of 4 queries is one 16x16x128 product, and a query's score sums its 4 rows. Grid (keys / 256, T / 32):
// the block stages 32 queries in LDS, each wave keeps 32 keys in registers and walks the 8 groups of 4 queries.
// Not bit-equal to the f32 kernel: q is rounded to fp16 (the release scores in fp8).
extern "C" __global__ void __launch_bounds__(256) nc_ix_score_wmma(float* score, const float* q, const float* wts,
                                                                   const _Float16* keys, int pos0, int stride, int T) {
    constexpr int D = 128, NH = 4, QT = 32, QS = D + 8;
    __shared__ __attribute__((aligned(16))) _Float16 qs[QT / 4][16][QS];
    __shared__ float ws[QT][NH];
    const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, hi = lane / 16;
    const int t0 = blockIdx.y * QT, k0 = blockIdx.x * 256;
    const int nmax = pos0 + min(t0 + QT, T);  // keys of the tile's last row
    if (k0 >= nmax) return;
    for (int e = tid; e < QT * NH * D; e += 256) {
        const int ql = e / (NH * D), h = (e / D) % NH, d = e % D;
        qs[ql / 4][(ql % 4) * NH + h][d] =
            t0 + ql < T ? (_Float16)q[(size_t)(t0 + ql) * NH * D + h * D + d] : (_Float16)0.f;
    }
    if (tid < QT * NH) ws[tid / NH][tid % NH] = t0 + tid / NH < T ? wts[(size_t)(t0 + tid / NH) * NH + tid % NH] : 0.f;
    const int kw = k0 + wave * 32;
    nc_h16 b[2][D / 16];
#pragma unroll
    for (int f = 0; f < 2; ++f) {
        const int s = min(kw + f * 16 + lane % 16, nmax - 1);
#pragma unroll
        for (int kf = 0; kf < D / 16; ++kf) b[f][kf] = *(const nc_h16*)(keys + (size_t)s * D + kf * 16);
    }
    __syncthreads();
    if (kw >= nmax) return;
    for (int g = 0; g < QT / 4; ++g) {
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            nc_f8 acc = (nc_f8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int kf = 0; kf < D / 16; ++kf) {
                const nc_h16 a = *(const nc_h16*)&qs[g][lane % 16][kf * 16];
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b[f][kf], acc);
            }
            // acc[r] is row 2r + hi: query r / 2 of the group, head 2 (r % 2) + hi
            float part[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float* w = ws[g * 4 + j];
                part[j] = w[hi] * fmaxf(acc[2 * j], 0.f) + w[2 + hi] * fmaxf(acc[2 * j + 1], 0.f);
                part[j] += __shfl_xor(part[j], 16, 32);
            }
            const int s = kw + f * 16 + lane % 16;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int ql = g * 4 + 2 * hi + j, t = t0 + ql;
                if (t < T && s <= pos0 + t) score[(size_t)t * stride + s] = part[2 * hi + j];
            }
        }
    }
}

// nc_vis_attn on WMMA (f16 operands, fp32 accumulation, online softmax in base 2): one block per 64 queries of one
// head, four waves of 16 queries, keys staged 64 at a time; q, k, v [P, H, 128].
extern "C" __global__ void __launch_bounds__(128) nc_vis_attn_wmma(float* out, const float* q, const float* k,
                                                                   const float* v, int P, int H, float scale) {
    constexpr int D = 128, KT = 64, NF = D / 16;
    __shared__ __attribute__((aligned(16))) _Float16 ks[KT][D + 8];
    __shared__ __attribute__((aligned(16))) _Float16 vt[D][KT + 8];
    __shared__ __attribute__((aligned(16))) _Float16 ps[4][16][KT + 8];
    const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
    const int h = blockIdx.y, q0 = blockIdx.x * 64 + wave * 16;
    nc_h16 qa[NF];
    {
        const float qs = scale * 1.4426950408889634f;
        const float* qr = q + ((size_t)min(q0 + lane % 16, P - 1) * H + h) * D;
#pragma unroll
        for (int f = 0; f < NF; ++f)
#pragma unroll
            for (int i = 0; i < 16; ++i) qa[f][i] = (_Float16)(qr[f * 16 + i] * qs);
    }
    nc_f8 o[NF];
#pragma unroll
    for (int f = 0; f < NF; ++f) o[f] = (nc_f8){0, 0, 0, 0, 0, 0, 0, 0};
    // accumulator element i of a lane is row 2 i + lane / 16 and column lane % 16
    float m[8], l[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.f;
    }
    for (int k0 = 0; k0 < P; k0 += KT) {
        __syncthreads();
        for (int e = tid; e < KT * D / 4; e += 128) {
            const int r = e / (D / 4), d = (e % (D / 4)) * 4, j = k0 + r;
            float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), vv = kv;
            if (j < P) {
                kv = *(const float4*)(k + ((size_t)j * H + h) * D + d);
                vv = *(const float4*)(v + ((size_t)j * H + h) * D + d);
            }
            ks[r][d] = (_Float16)kv.x;
            ks[r][d + 1] = (_Float16)kv.y;
            ks[r][d + 2] = (_Float16)kv.z;
            ks[r][d + 3] = (_Float16)kv.w;
            vt[d][r] = (_Float16)vv.x;
            vt[d + 1][r] = (_Float16)vv.y;
            vt[d + 2][r] = (_Float16)vv.z;
            vt[d + 3][r] = (_Float16)vv.w;
        }
        __syncthreads();
        nc_f8 s[4];
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            s[f] = (nc_f8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int c = 0; c < NF; ++c) {
                const nc_h16 b = *(const nc_h16*)&ks[f * 16 + lane % 16][c * 16];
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
        // the probabilities go through LDS to become A operands (a row per lane instead of a column)
#pragma unroll
        for (int f = 0; f < 4; ++f)
#pragma unroll
            for (int i = 0; i < 8; ++i) ps[wave][2 * i + lane / 16][f * 16 + lane % 16] = (_Float16)s[f][i];
        __syncthreads();
#pragma unroll
        for (int kc = 0; kc < KT / 16; ++kc) {
            const nc_h16 pa = *(const nc_h16*)&ps[wave][lane % 16][kc * 16];
#pragma unroll
            for (int f = 0; f < NF; ++f) {
                const nc_h16 b = *(const nc_h16*)&vt[f * 16 + lane % 16][kc * 16];
                o[f] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, b, o[f]);
            }
        }
    }
#pragma unroll
    for (int f = 0; f < NF; ++f)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qq = q0 + 2 * i + lane / 16, d = f * 16 + lane % 16;
            if (qq < P) out[((size_t)qq * H + h) * D + d] = o[f][i] / l[i];
        }
}
#endif
