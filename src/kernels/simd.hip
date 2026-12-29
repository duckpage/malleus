// Tiled SIMD GEMM for the prefill of a target without matrix cores (gfx90c and anything else without WMMA).
//
// out[T, N] (+)= xh[T, K] * W[N, K]^T, with xh fp16 and already rotated (`hadamard128_simd`) and W at 4 bits (one
// fp16 scale per 128 weights) or 8 bits (one fp32 scale per row). Block = 128 rows x 64 tokens: the unpacked weights
// of a K chunk go to LDS once, so a weight is read from memory once per 64 tokens. Each group of 64 lanes owns 16
// tokens and a lane two rows: the packed fp16 FMA does both rows at once, twice the fp32 rate, and the activations,
// the same for the whole wave, come through the scalar cache into SGPRs (#382).
//
// Numerics: the weight is its integer over 128 (8 over 4 bits), exact in fp16; 32 products are summed in fp16, then
// scaled and added in fp32. Not bit-identical to the GEMV and does not need to be: this kernel only serves prefill.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#define SGEMM_N 128   // output rows a block, two a lane: the grid in engine.rs
#define SGEMM_T 64    // tokens a block
#define SGEMM_WT 16   // tokens a wave of 64 lanes
#define SGEMM_KCH 32  // K a weight stage and a fp16 partial sum

typedef _Float16 sg_h2 __attribute__((ext_vector_type(2)));
typedef _Float16 sg_h8 __attribute__((ext_vector_type(8)));
typedef const __attribute__((address_space(4))) sg_h8* sg_sptr;  // constant space: a uniform read is an s_load

// Randomized Hadamard on 128-wide blocks, fp16 output.
extern "C" __global__ void __launch_bounds__(128) hadamard128_simd(_Float16* out, const float* x, const int8_t* signs,
                                                                  int K) {
    __shared__ float s[128];
    const size_t base = (size_t)blockIdx.x * 128;
    const int i = threadIdx.x;
    s[i] = x[base + i] * (float)signs[i];
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1) {
        const int j = i ^ h;
        const float a = s[i], b = s[j];
        __syncthreads();
        s[i] = (i & h) ? b - a : a + b;
        __syncthreads();
    }
    out[base + i] = (_Float16)(s[i] * 0.08838834764831845f);
}

struct StageMls4 {
    const uint8_t* q;
    const __half* sc;
    int G;
    // four weights of row n from k, a byte each
    __device__ __forceinline__ int32_t word(int n, int k, int K) const {
        const uint32_t w = *(const uint16_t*)(q + (size_t)n * (K / 2) + k / 2);
        return (int32_t)(((w & 0xfu) << 4) | ((w & 0xf0u) << 8) | ((w & 0xf00u) << 12) | ((w & 0xf000u) << 16));
    }
    __device__ __forceinline__ float scale(int n, int k) const {
        return __half2float(sc[(size_t)n * G + k / 128]) * 8.f;
    }
};

struct StageMls8 {
    const int8_t* q;
    const float* sc;
    __device__ __forceinline__ int32_t word(int n, int k, int K) const {
        return *(const int32_t*)(q + (size_t)n * K + k);
    }
    __device__ __forceinline__ float scale(int n, int) const { return sc[n] * 128.f; }
};

// One tile: rows [row0, row0 + rows) of x and of out, columns [n0, n0 + SGEMM_N) of out, all K. The tokens past
// `rows` repeat the last valid one (their outputs are not stored), so nothing is read past the end of x.
template <typename Stage>
__device__ __forceinline__ void sgemm_tile(float* out, const _Float16* x, int row0, int rows, int n0, int N, int K,
                                           int accumulate, const Stage& stage) {
    // [lane][k]: eight k of a lane's two rows are one contiguous read
    __shared__ __attribute__((aligned(16))) sg_h2 ws[SGEMM_KCH / 4][SGEMM_N / 2][4];
    const int lane = threadIdx.x % 64;
    const int t0 = (int)__builtin_amdgcn_readfirstlane(threadIdx.x / 64) * SGEMM_WT;
    const bool live = t0 < rows;
    const int na = min(n0 + 2 * lane, N - 1), nb = min(n0 + 2 * lane + 1, N - 1);
    float acc[2][SGEMM_WT];
#pragma unroll
    for (int i = 0; i < SGEMM_WT; ++i) acc[0][i] = acc[1][i] = 0.f;

    for (int k0 = 0; k0 < K; k0 += SGEMM_KCH) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < SGEMM_KCH / 4 * (SGEMM_N / 2) / 256; ++i) {
            const int e = i * 256 + threadIdx.x, k4 = e / (SGEMM_N / 2), r = e % (SGEMM_N / 2);
            const int32_t a = stage.word(min(n0 + 2 * r, N - 1), k0 + k4 * 4, K);
            const int32_t b = stage.word(min(n0 + 2 * r + 1, N - 1), k0 + k4 * 4, K);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                ws[k4][r][j] = (sg_h2){(_Float16)((float)((a << (24 - 8 * j)) >> 24) * 0.0078125f),
                                       (_Float16)((float)((b << (24 - 8 * j)) >> 24) * 0.0078125f)};
        }
        __syncthreads();
        if (!live) continue;
        sg_h2 h[SGEMM_WT];
#pragma unroll
        for (int i = 0; i < SGEMM_WT; ++i) h[i] = (sg_h2)(_Float16)0;
#pragma unroll
        for (int k8 = 0; k8 < SGEMM_KCH; k8 += 8) {
            sg_h8 xv[SGEMM_WT];
            // The empty asms keep the reads of a step after the FMAs of the one before, and the addresses a chain:
            // hoisted together they do not fit the SGPRs and spill.
            const char* p = (const char*)(x + (size_t)(row0 + t0) * K + k0 + k8);
            __asm__ volatile("" : "+s"(p), "+v"(h[0]));
#pragma unroll
            for (int i = 0; i < SGEMM_WT; ++i) {
                xv[i] = *(sg_sptr)p;
                p += t0 + i < rows - 1 ? (size_t)K * 2 : 0;
                __asm__("" : "+s"(p));
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const sg_h2 w = ws[(k8 + k) / 4][lane][k % 4];
#pragma unroll
                for (int i = 0; i < SGEMM_WT; ++i) h[i] = (sg_h2)xv[i][k] * w + h[i];
            }
        }
        const float sa = stage.scale(na, k0), sb = stage.scale(nb, k0);
#pragma unroll
        for (int i = 0; i < SGEMM_WT; ++i) {
            acc[0][i] = fmaf((float)h[i].x, sa, acc[0][i]);
            acc[1][i] = fmaf((float)h[i].y, sb, acc[1][i]);
        }
    }

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int nn = n0 + 2 * lane + j;
#pragma unroll
        for (int i = 0; i < SGEMM_WT; ++i)
            if (nn < N && t0 + i < rows) {
                float* o = out + (size_t)(row0 + t0 + i) * N + nn;
                *o = accumulate ? *o + acc[j][i] : acc[j][i];
            }
    }
}

extern "C" __global__ void __launch_bounds__(256) gemm_simd_mls4(float* out, const _Float16* xh, const uint8_t* q,
                                                                const __half* sc, int T, int N, int K, int accumulate) {
    const int row0 = blockIdx.y * SGEMM_T;
    sgemm_tile(out, xh, row0, min(SGEMM_T, T - row0), blockIdx.x * SGEMM_N, N, K, accumulate,
               StageMls4{q, sc, K / 128});
}

extern "C" __global__ void __launch_bounds__(256) gemm_simd_mls8(float* out, const _Float16* xh, const int8_t* q,
                                                                const float* sc, int T, int N, int K, int accumulate) {
    const int row0 = blockIdx.y * SGEMM_T;
    sgemm_tile(out, xh, row0, min(SGEMM_T, T - row0), blockIdx.x * SGEMM_N, N, K, accumulate, StageMls8{q, sc});
}

// Gathers the (token, slot) pairs by their sorted position: xg[r] = xr[perm[r] / slots]. The MoE needs the rotated
// activations in the order `moe_sort` produced, where all the pairs of one expert are adjacent.
extern "C" __global__ void __launch_bounds__(256) moe_gather_f32(float* xg, const float* xr, const int* perm, int slots,
                                                                 int P, int K) {
    const int r = blockIdx.x, t = perm[r] / slots;
    const float4* src = (const float4*)(xr + (size_t)t * K);
    float4* dst = (float4*)(xg + (size_t)r * K);
    for (int k = threadIdx.x; k < K / 4; k += 256) dst[k] = src[k];
}


// Grouped MoE, one block per expert tile and N chunk: the tile's activations (up to eight tokens) are staged in LDS
// once per K chunk, each thread owns two rows of N and all eight tokens (sixteen accumulators), and the expert's
// weights are streamed once — eight words per row per K chunk, which is exactly one 32-byte sector, so nothing is
// wasted on the row stride. That is the shape the traffic allows: 1 MB of weights and 64 KB of activations per
// expert, against the 1.5 MB per (token, slot) the per-pair path reads.
#define MOE_T 8
#define MOE_RPT 2
#define MOE_BN (256 * MOE_RPT)
#define MOE_KCH 64

extern "C" __global__ void __launch_bounds__(256) moe_gemm_expert(float* out, const float* xg, const uint8_t* q,
                                                                 const __half* sc, const int* offs, const int2* tiles,
                                                                 const int* ntiles, int N, int K) {
    const int tile = blockIdx.x;
    if (tile >= *ntiles) return;
    const int2 td = tiles[tile];
    const int e = td.x, r0 = offs[e] + td.y, rows = min(MOE_T, offs[e + 1] - r0);
    if (rows <= 0) return;
    const int n0 = blockIdx.y * MOE_BN + threadIdx.x * MOE_RPT;
    if (n0 >= N) return;
    const int G = K / 128;
    const uint8_t* qe = q + (size_t)e * N * (K / 2);
    const __half* se = sc + (size_t)e * N * G;
    __shared__ float xs[MOE_T][MOE_KCH + 4];
    float acc[MOE_RPT][MOE_T];
#pragma unroll
    for (int r = 0; r < MOE_RPT; ++r)
#pragma unroll
        for (int a = 0; a < MOE_T; ++a) acc[r][a] = 0.f;

    for (int k0 = 0; k0 < K; k0 += MOE_KCH) {
        __syncthreads();
        for (int i = threadIdx.x * 4; i < MOE_T * MOE_KCH; i += 256 * 4) {
            const int r = i / MOE_KCH, k = i % MOE_KCH;
            const int tt = min(r, rows - 1);
            *(float4*)&xs[r][k] = *(const float4*)(xg + (size_t)(r0 + tt) * K + k0 + k);
        }
        __syncthreads();
        uint32_t w[MOE_RPT][8];
        float s[MOE_RPT];
#pragma unroll
        for (int r = 0; r < MOE_RPT; ++r) {
            const int n = min(n0 + r, N - 1);
            const uint4* p = (const uint4*)(qe + (size_t)n * (K / 2) + k0 / 2);
            const uint4 a0 = p[0], a1 = p[1];
            w[r][0] = a0.x, w[r][1] = a0.y, w[r][2] = a0.z, w[r][3] = a0.w;
            w[r][4] = a1.x, w[r][5] = a1.y, w[r][6] = a1.z, w[r][7] = a1.w;
            s[r] = __half2float(se[(size_t)n * G + k0 / 128]);
        }
#pragma unroll
        for (int word = 0; word < 8; ++word) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float xv[MOE_T];
#pragma unroll
                for (int a = 0; a < MOE_T; ++a) xv[a] = xs[a][word * 8 + j];
#pragma unroll
                for (int r = 0; r < MOE_RPT; ++r) {
                    const float wv = (float)(((int32_t)(w[r][word] << (28 - 4 * j))) >> 28) * s[r];
#pragma unroll
                    for (int a = 0; a < MOE_T; ++a) acc[r][a] += xv[a] * wv;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < MOE_RPT; ++r) {
        const int n = n0 + r;
        if (n >= N) break;
#pragma unroll
        for (int a = 0; a < MOE_T; ++a)
            if (a < rows) out[(size_t)(r0 + a) * N + n] = acc[r][a];
    }
}
