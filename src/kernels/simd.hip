// Tiled SIMD GEMM for the prefill of a target without matrix cores (gfx90c and anything else without WMMA).
//
// out[T, N] (+)= xr[T, K] * W[N, K]^T, with xr fp32 and already rotated and W at 4 bits (one fp16 scale per 128
// weights) or 8 bits (one fp32 scale per row). Block = 64 rows x 64 tokens over one K chunk of 64: the activations
// and the *unpacked* weights of the chunk go to LDS once, and every lane then streams FMAs out of LDS. A weight
// therefore reaches the ALUs once per 64 tokens instead of once per token, which is the whole difference between
// the per-token GEMV the profile started from (31 tok/s of prefill) and this.
//
// Thread (tx, ty) = (threadIdx.x % 16, threadIdx.x / 16) owns tokens [ty*4, +4) and rows [tx*4, +4): sixteen
// accumulators per lane, eight LDS reads per sixteen FMAs. The LDS stride is padded to 68 floats: 68 % 32 = 4, so
// the sixteen lanes that walk rows hit four different banks and the sixteen that share a row broadcast.
//
// Numerics: weight = (int)nibble * scale in fp32 (the same product the GEMV forms), activations fp32, FMA fp32 with
// no contraction reordering: the sum per output is over k in ascending order, so a row is reproducible, but it is
// not bit-identical to the GEMV layout (different reduction tree) and does not need to be: this kernel only serves
// prefill (t >= 8), which has no serial counterpart to match.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#define SGEMM_BN 48
/// Weight tiles an N block covers: the activation tile is staged once per K chunk and used for all of them, which is
/// what costs in the projections (the activations are re-read once per N block otherwise).
#define SGEMM_NB 4
#define SGEMM_TN 4
#define SGEMM_KCH 16
#define SGEMM_STRIDE (SGEMM_KCH + 4)

struct StageMls4 {
    const uint8_t* q;
    const __half* sc;
    int G;

    // ws[r][k] = nibble(q, n0 + r, k0 + k) * scale(n0 + r, (k0 + k) / 128), eight weights per 32-bit word.
    __device__ __forceinline__ void operator()(float ws[SGEMM_BN][SGEMM_STRIDE], int n0, int k0, int N, int K) const {
        for (int e = threadIdx.x; e < SGEMM_BN * (SGEMM_KCH / 8); e += 256) {
            const int r = e / (SGEMM_KCH / 8), k8 = (e % (SGEMM_KCH / 8)) * 8;
            const int n = min(n0 + r, N - 1);
            const uint32_t w = *(const uint32_t*)(q + (size_t)n * (K / 2) + (k0 + k8) / 2);
            const float s = __half2float(sc[(size_t)n * G + (k0 + k8) / 128]);
#pragma unroll
            for (int j = 0; j < 8; ++j) ws[r][k8 + j] = (float)(((int32_t)(w << (28 - 4 * j))) >> 28) * s;
        }
    }
};

struct StageMls8 {
    const int8_t* q;
    const float* sc;

    // ws[r][k] = q[n0 + r][k0 + k] * scale(n0 + r), eight weights per 64-bit word.
    __device__ __forceinline__ void operator()(float ws[SGEMM_BN][SGEMM_STRIDE], int n0, int k0, int N, int K) const {
        for (int e = threadIdx.x; e < SGEMM_BN * (SGEMM_KCH / 8); e += 256) {
            const int r = e / (SGEMM_KCH / 8), k8 = (e % (SGEMM_KCH / 8)) * 8;
            const int n = min(n0 + r, N - 1);
            const int8_t* p = q + (size_t)n * K + k0 + k8;
            const float s = sc[n];
#pragma unroll
            for (int j = 0; j < 8; ++j) ws[r][k8 + j] = (float)p[j] * s;
        }
    }
};

// BT is the token tile and TM = BT / 16 keeps the 256 threads laid out as 16 token groups x 16 row groups. Below a
// tile the per-token GEMV is the better deal (each weight is used once per token there, and nothing is wasted on a
// partial tile), so the selector sends only t > 32 here.
// One tile: rows [row0, row0 + rows) of x and of out (the same row space), columns [n0, n0 + BN) of out, all K.
// `rows` <= BT; the rows of the tile past it repeat the last valid one (their outputs are not stored) so nothing is
// ever read past the end of the activation matrix.
template <int BT, typename Stage>
__device__ __forceinline__ void sgemm_tile(float* out, const float* x, int row0, int rows, int n0, int N, int K,
                                           int accumulate, const Stage& stage) {
    // 256 threads as TG token groups x RG row groups: a tile of 64 tokens gives 4 tokens and 4 rows per thread
    // (16 accumulators), a tile of 8 gives 1 token and 2 rows (2 accumulators, so the block runs at four waves —
    // which is what a grouped MoE tile needs, since it is a stream of weights with almost no arithmetic).
    constexpr int TG = BT < 16 ? BT : 16;
    constexpr int RG = 256 / TG;
    constexpr int TM = BT / TG;
    constexpr int TN = SGEMM_BN / RG;
    __shared__ float xs[BT][SGEMM_STRIDE];
    __shared__ float ws[SGEMM_NB][SGEMM_BN][SGEMM_STRIDE];
    const int tx = threadIdx.x % RG, ty = threadIdx.x / RG;
    float acc[SGEMM_NB][TM][TN];
#pragma unroll
    for (int b = 0; b < SGEMM_NB; ++b)
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) acc[b][i][j] = 0.f;

    for (int k0 = 0; k0 < K; k0 += SGEMM_KCH) {
        __syncthreads();
        // Activations of the chunk, one float4 per step; rows past T repeat the last token (their outputs are not
        // stored) so the tile is never read out of bounds.
        for (int e = threadIdx.x * 4; e < BT * SGEMM_KCH; e += 256 * 4) {
            const int r = e / SGEMM_KCH, k = e % SGEMM_KCH;
            const int tt = min(row0 + r, row0 + rows - 1);
            *(float4*)&xs[r][k] = *(const float4*)(x + (size_t)tt * K + k0 + k);
        }
#pragma unroll
        for (int b = 0; b < SGEMM_NB; ++b) stage(ws[b], n0 + b * SGEMM_BN, k0, N, K);
        __syncthreads();

#pragma unroll 4
        for (int k = 0; k < SGEMM_KCH; ++k) {
            float xv[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) xv[i] = xs[ty * TM + i][k];
#pragma unroll
            for (int b = 0; b < SGEMM_NB; ++b) {
                float wv[TN];
#pragma unroll
                for (int j = 0; j < TN; ++j) wv[j] = ws[b][tx * TN + j][k];
#pragma unroll
                for (int i = 0; i < TM; ++i)
#pragma unroll
                    for (int j = 0; j < TN; ++j) acc[b][i][j] += xv[i] * wv[j];
            }
        }
    }

#pragma unroll
    for (int b = 0; b < SGEMM_NB; ++b)
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int tt = row0 + ty * TM + i, nn = n0 + b * SGEMM_BN + tx * TN + j;
                if (ty * TM + i < rows && nn < N) {
                    float* o = out + (size_t)tt * N + nn;
                    *o = accumulate ? *o + acc[b][i][j] : acc[b][i][j];
                }
            }
}

extern "C" __global__ void __launch_bounds__(256) gemm_simd_mls4(float* out, const float* xr, const uint8_t* q,
                                                                const __half* sc, int T, int N, int K, int accumulate) {
    const int row0 = blockIdx.y * 64;
    sgemm_tile<64>(out, xr, row0, min(64, T - row0), blockIdx.x * (SGEMM_BN * SGEMM_NB), N, K, accumulate,
                   StageMls4{q, sc, K / 128});
}


extern "C" __global__ void __launch_bounds__(256) gemm_simd_mls8(float* out, const float* xr, const int8_t* q,
                                                                const float* sc, int T, int N, int K, int accumulate) {
    const int row0 = blockIdx.y * 64;
    sgemm_tile<64>(out, xr, row0, min(64, T - row0), blockIdx.x * (SGEMM_BN * SGEMM_NB), N, K, accumulate,
                   StageMls8{q, sc});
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
