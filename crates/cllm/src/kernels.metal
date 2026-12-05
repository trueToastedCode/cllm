// cllm Metal kernels. Compiled at runtime from source (no Xcode needed).
// Conventions: activations are float32, KV cache is half, weights are our compressed format
// ("q": per-group half scale + bits-wide codebook indices packed LSB-first in uint32 words)
// or dense half for verification runs.
//
// Compiled per device with preprocessor macros (gpu.rs, from detected capabilities):
//   CLLM_SIMDGROUP_MATRIX  1 = Apple GPU family 7+: prefill GEMM on simdgroup_matrix (8x8 MMA);
//                          0 = portable tiled GEMM (threadgroup memory only; AMD/Intel GPUs)
//   SIMD_W                 threads per simdgroup as a compile-time constant (Apple GPUs: 32u);
//                          0u = read it at runtime ([[threads_per_simdgroup]]; AMD: 32 or 64)
#include <metal_stdlib>
#ifndef CLLM_SIMDGROUP_MATRIX
#define CLLM_SIMDGROUP_MATRIX 1
#endif
#ifndef SIMD_W
#define SIMD_W 32u
#endif
#if CLLM_SIMDGROUP_MATRIX
#include <metal_simdgroup_matrix>
#endif
using namespace metal;

#define TG 256u          // threads per threadgroup for most kernels
#define MAX_CTX 4096u    // attention scratch (threadgroup memory: 16 KiB)

// SIMD width: kernels that use it add SW_ARG to their parameters and read SW_VAL.
// RED_N sizes per-simdgroup reduction arrays (enough for SIMD widths down to 4).
#if SIMD_W
#define SW_ARG
#define SW_VAL SIMD_W
#define RED_N (TG / SIMD_W)
#else
#define SW_ARG , uint sw_rt [[threads_per_simdgroup]]
#define SW_VAL sw_rt
#define RED_N (TG / 4u)
#endif

// Code j of a packed group of G B-bit codes, bit-planar layout (see quant.rs): B is split into
// planes of 8/4/2/1 bits stored one after another; within a plane of width k each word holds
// 32/k codes, so nothing straddles a word. All of this is compile-time constant once unrolled.
template<uint K>
inline uint plane_code(thread const uint* p, uint j) {
    constexpr uint PER = 32u / K;
    return (p[j / PER] >> ((j % PER) * K)) & ((1u << K) - 1u);
}

template<uint B, uint G>
inline uint get_code(thread const uint* w, uint j) {
    uint code = 0u, shift = 0u, base = 0u;
    if (B & 8u) { code |= plane_code<8>(w + base, j) << shift; shift += 8u; base += G * 8u / 32u; }
    if (B & 4u) { code |= plane_code<4>(w + base, j) << shift; shift += 4u; base += G * 4u / 32u; }
    if (B & 2u) { code |= plane_code<2>(w + base, j) << shift; shift += 2u; base += G * 2u / 32u; }
    if (B & 1u) { code |= plane_code<1>(w + base, j) << shift; }
    return code;
}

// ------------------------------------------------------------------ compressed mat x vec
// y[N] = W[N,K] . x[K], W in our format. Each simdgroup (SW threads, 32 on Apple GPUs) computes
// R rows (R = 4/2/1 depending on words per group, to bound register use; capped at QMV_RMAX);
// QMV_TG / SW simdgroups per threadgroup. Lane l handles groups l, l+SW, ...; every x value it loads is reused for all
// R rows (x traffic / R). Packed words are loaded as uint4 when possible. The codebook lives
// in threadgroup memory; the group scale is applied once per group to the partial dot product.
// Host side must use the same R: see ops::qmv_rows_per_simdgroup.
#ifndef QMV_RMAX
#define QMV_RMAX 4u      // gpu.rs Tune::qmv_rmax
#endif
#ifndef QMV_TG
#define QMV_TG 256u      // gpu.rs Tune::qmv_tg (threads per threadgroup of qmv)
#endif
template<uint WPG> constexpr uint qmv_r0() { return WPG <= 8u ? 4u : (WPG <= 16u ? 2u : 1u); }
template<uint WPG> constexpr uint qmv_r() { return qmv_r0<WPG>() < QMV_RMAX ? qmv_r0<WPG>() : QMV_RMAX; }
// Inner-loop unrolling (gpu.rs Tune::qmv_unroll): 0 = full (Apple), else unroll(N). Off Apple it
// must stay <= 16: the AMD compiler (macOS 15, RX 5700 XT) miscompiles the fully unrolled G=128,
// R=4 case (row 1 of every 4 came out wrong; caught by tests/gpu_ops.rs qmv_matches_cpu_all_formats).
#ifndef QMV_UNROLL_N
#define QMV_UNROLL_N 0
#endif
#define CLLM_STR(x) #x
#if QMV_UNROLL_N
#define QMV_PRAGMA_UNROLL _Pragma(CLLM_STR(unroll(QMV_UNROLL_N)))
#else
#define QMV_PRAGMA_UNROLL _Pragma("unroll")
#endif

// Load one group's packed words with the widest aligned vector loads (16 B, else 8 B).
// A group starts at a multiple of WPG*4 bytes, so uint4 needs WPG%4==0 and uint2 WPG%2==0.
template<uint WPG>
inline void load_words(device const uint* wr, thread uint* w) {
    if (WPG % 4u == 0u) {
        device const uint4* v = (device const uint4*)wr;
        for (uint i = 0; i < WPG / 4u; i++) {
            const uint4 t = v[i];
            w[4 * i] = t.x; w[4 * i + 1] = t.y; w[4 * i + 2] = t.z; w[4 * i + 3] = t.w;
        }
    } else if (WPG % 2u == 0u) {
        device const uint2* v = (device const uint2*)wr;
        for (uint i = 0; i < WPG / 2u; i++) {
            const uint2 t = v[i];
            w[2 * i] = t.x; w[2 * i + 1] = t.y;
        }
    } else {
        for (uint i = 0; i < WPG; i++) w[i] = wr[i];
    }
}
#define QMV_ARGS \
    device const uint*  W  [[buffer(0)]], \
    device const half*  S  [[buffer(1)]], \
    device const half*  CB [[buffer(2)]], \
    device const float* x  [[buffer(3)]], \
    device float*       y  [[buffer(4)]], \
    constant uint&      N  [[buffer(5)]], \
    constant uint&      K  [[buffer(6)]], \
    uint tg   [[threadgroup_position_in_grid]], \
    uint sg   [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint tid  [[thread_index_in_threadgroup]] \
    SW_ARG

template<uint B, uint G>
kernel void qmv(QMV_ARGS) {
    constexpr uint NL = 1u << B;
    constexpr uint WPG = G * B / 32u;
    const uint SW = SW_VAL;
    threadgroup float lut[NL];
    for (uint i = tid; i < NL; i += QMV_TG) lut[i] = float(CB[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint R = qmv_r<WPG>();
    const uint row0 = (tg * (QMV_TG / SW) + sg) * R;
    if (row0 >= N) return;
    const uint ng = K / G;
    uint rr[R];
    for (uint r = 0; r < R; r++) rr[r] = min(row0 + r, N - 1u);  // clamp: tail rows discarded
    float acc[R];
    for (uint r = 0; r < R; r++) acc[r] = 0.0f;
    for (uint g = lane; g < ng; g += SW) {
        uint w[R][WPG];
        for (uint r = 0; r < R; r++) {
            device const uint* wr = W + ((ulong)rr[r] * ng + g) * WPG;
            load_words<WPG>(wr, w[r]);
        }
        device const float4* xv = (device const float4*)(x + g * G);
        float part[R];
        for (uint r = 0; r < R; r++) part[r] = 0.0f;
        QMV_PRAGMA_UNROLL
        for (uint j = 0; j < G; j += 4u) {
            const float4 xx = xv[j >> 2];
            for (uint r = 0; r < R; r++) {
                part[r] += lut[get_code<B, G>(w[r], j)]      * xx.x
                         + lut[get_code<B, G>(w[r], j + 1u)] * xx.y
                         + lut[get_code<B, G>(w[r], j + 2u)] * xx.z
                         + lut[get_code<B, G>(w[r], j + 3u)] * xx.w;
            }
        }
        for (uint r = 0; r < R; r++) acc[r] += part[r] * float(S[(ulong)rr[r] * ng + g]);
    }
    for (uint r = 0; r < R; r++) {
        const float s = simd_sum(acc[r]);
        if (lane == 0 && row0 + r < N) y[row0 + r] = s;
    }
}

// Embedding lookup from a compressed table: decode row tokens[pos] into out[K].
#define EMB_ARGS \
    device const uint*  W      [[buffer(0)]], \
    device const half*  S      [[buffer(1)]], \
    device const half*  CB     [[buffer(2)]], \
    device const uint*  tokens [[buffer(3)]], \
    device float*       out    [[buffer(4)]], \
    constant uint&      K      [[buffer(5)]], \
    constant uint&      pos0   [[buffer(6)]], \
    uint2 gid [[thread_position_in_grid]]

// gid.x = group within the row, gid.y = token t (row tokens[pos0 + t] -> out[t, :])
template<uint B, uint G>
kernel void embed_q(EMB_ARGS) {
    constexpr uint WPG = G * B / 32u;
    const uint ng = K / G;
    if (gid.x >= ng) return;
    const ulong row = tokens[pos0 + gid.y];
    device const uint* wr = W + (row * ng + gid.x) * WPG;
    uint w[WPG];
    for (uint i = 0; i < WPG; i++) w[i] = wr[i];
    const float s = float(S[row * ng + gid.x]);
    device float* o = out + (ulong)gid.y * K + gid.x * G;
    for (uint j = 0; j < G; j++) o[j] = s * float(CB[get_code<B, G>(w, j)]);
}

// ------------------------------------------------------------------ compressed mat x mat (prefill)
// y[T,N] = x[T,K] . W[N,K]^T, tiled GEMM on the simdgroup-matrix units (8x8 MMA).
// A threadgroup owns a 64-row x 32-token output tile. Per 64-wide K chunk it (1) loads the
// activation tile x[32 tok x 64] into threadgroup memory, (2) decodes the weight tile
// W[64 rows x 64] from our format into threadgroup memory (each weight decoded exactly once per
// 32 tokens), (3) each of the 8 simdgroups multiplies its 8 rows by the 4 token sub-tiles.
#define MM_ROWS 64u   // output rows per threadgroup   (ops.rs MM_ROWS)
#define MM_TOK  32u   // tokens per threadgroup        (ops.rs MM_TOK)
#define MM_KC   64u   // K chunk                       (K must be a multiple)

// Code j of a group read straight from device memory (runtime j, bit-planar layout).
template<uint B, uint G>
inline uint code_dev(device const uint* gw, uint j) {
    uint code = 0u, shift = 0u, base = 0u;
    if (B & 8u) { code |= ((gw[base + j / 4u] >> ((j % 4u) * 8u)) & 255u) << shift; shift += 8u; base += G * 8u / 32u; }
    if (B & 4u) { code |= ((gw[base + j / 8u] >> ((j % 8u) * 4u)) & 15u) << shift; shift += 4u; base += G * 4u / 32u; }
    if (B & 2u) { code |= ((gw[base + j / 16u] >> ((j % 16u) * 2u)) & 3u) << shift; shift += 2u; base += G * 2u / 32u; }
    if (B & 1u) { code |= ((gw[base + j / 32u] >> (j % 32u)) & 1u) << shift; }
    return code;
}

#define QMM_ARGS \
    device const uint*  W  [[buffer(0)]], \
    device const half*  S  [[buffer(1)]], \
    device const half*  CB [[buffer(2)]], \
    device const float* x  [[buffer(3)]], \
    device float*       y  [[buffer(4)]], \
    constant uint&      N  [[buffer(5)]], \
    constant uint&      K  [[buffer(6)]], \
    constant uint&      T  [[buffer(7)]], \
    uint2 tg  [[threadgroup_position_in_grid]], \
    uint sg   [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint tid  [[thread_index_in_threadgroup]]

#if CLLM_SIMDGROUP_MATRIX
template<uint B, uint G>
kernel void qmm(QMM_ARGS) {
    constexpr uint NL = 1u << B;
    constexpr uint WPG = G * B / 32u;
    threadgroup float lut[NL];
    threadgroup float xs[MM_TOK * MM_KC];    //  8 KiB activation tile
    threadgroup float wt[MM_ROWS * MM_KC];   // 16 KiB decoded weight tile (reused for output)
    for (uint i = tid; i < NL; i += TG) lut[i] = float(CB[i]);
    const uint row0 = tg.x * MM_ROWS, t0 = tg.y * MM_TOK;
    const uint ng = K / G;
    simdgroup_float8x8 acc[4];
    for (uint i = 0; i < 4u; i++) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    // decode assignment: thread -> (row dr, 16 consecutive k at dk); 16 divides every group size
    const uint dr = tid >> 2, dk = (tid & 3u) * 16u;
    const uint wrow = min(row0 + dr, N - 1u);
    for (uint k0 = 0; k0 < K; k0 += MM_KC) {
        threadgroup_barrier(mem_flags::mem_threadgroup);  // lut ready / previous tiles consumed
        for (uint i = tid; i < MM_TOK * MM_KC / 4u; i += TG) {
            const uint t = i / (MM_KC / 4u), c4 = i % (MM_KC / 4u);
            float4 v = 0.0f;
            if (t0 + t < T) v = *(device const float4*)(x + (ulong)(t0 + t) * K + k0 + c4 * 4u);
            *(threadgroup float4*)(xs + t * MM_KC + c4 * 4u) = v;
        }
        {
            const uint k = k0 + dk, g = k / G, j0 = k % G;
            device const uint* gw = W + ((ulong)wrow * ng + g) * WPG;
            const float s = float(S[(ulong)wrow * ng + g]);
            threadgroup float* dst = wt + dr * MM_KC + dk;
            for (uint j = 0; j < 16u; j++) dst[j] = s * lut[code_dev<B, G>(gw, j0 + j)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < MM_KC; kk += 8u) {
            simdgroup_float8x8 bm;   // B[k][r] = W[row0 + sg*8 + r][k0 + kk + k]
            simdgroup_load(bm, wt + (sg * 8u) * MM_KC + kk, MM_KC, ulong2(0, 0), true);
            for (uint tt = 0; tt < 4u; tt++) {
                simdgroup_float8x8 am;   // A[t][k] = x[t0 + tt*8 + t][k0 + kk + k]
                simdgroup_load(am, xs + (tt * 8u) * MM_KC + kk, MM_KC);
                simdgroup_multiply_accumulate(acc[tt], am, bm, acc[tt]);
            }
        }
    }
    // stage the [32 tok x 64 rows] tile in threadgroup memory, then a bounds-checked copy to y
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint tt = 0; tt < 4u; tt++) simdgroup_store(acc[tt], wt + (tt * 8u) * MM_ROWS + sg * 8u, MM_ROWS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < MM_TOK * MM_ROWS; i += TG) {
        const uint t = i / MM_ROWS, r = i % MM_ROWS;
        if (t0 + t < T && row0 + r < N) y[(ulong)(t0 + t) * N + row0 + r] = wt[i];
    }
}
#else
// Portable version (any Metal GPU, any SIMD width): same 64-row x 32-token tile, plain
// threadgroup-memory GEMM with MMP_TG = 128 threads (ops.rs MM_PORTABLE_TG). Tiles are stored
// k-major (wt[k][row], xs[k][tok]) so per k each thread reads one float4 of 4 rows and one float4
// of 4 tokens and does 16 FMAs: thread -> rows 4rq..4rq+3 (rq = tid % 16), tokens 4tq..4tq+3
// (tq = tid / 16). WLD pads the weight tile rows to spread the decode writes over memory banks.
#define MMP_TG 128u
#define MM_WLD (MM_ROWS + 4u)
template<uint B, uint G>
kernel void qmm(QMM_ARGS) {
    constexpr uint NL = 1u << B;
    constexpr uint WPG = G * B / 32u;
    threadgroup float lut[NL];
    threadgroup float xs[MM_KC * MM_TOK];    //  8 KiB activation tile, xs[k * 32 + t]
    threadgroup float wt[MM_KC * MM_WLD];    // 17 KiB decoded weight tile, wt[k * WLD + r]
    for (uint i = tid; i < NL; i += MMP_TG) lut[i] = float(CB[i]);
    const uint row0 = tg.x * MM_ROWS, t0 = tg.y * MM_TOK;
    const uint ng = K / G;
    const uint rq = tid % 16u, tq = tid / 16u;
    float4 acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};   // acc[i] = rows 4rq..+3 for token 4tq + i
    // decode assignment: thread -> (row dr, 32 consecutive k at dk); 32 divides every group size
    const uint dr = tid >> 1, dk = (tid & 1u) * 32u;
    const uint wrow = min(row0 + dr, N - 1u);
    for (uint k0 = 0; k0 < K; k0 += MM_KC) {
        threadgroup_barrier(mem_flags::mem_threadgroup);  // lut ready / previous tiles consumed
        for (uint i = tid; i < MM_TOK * MM_KC / 4u; i += MMP_TG) {
            const uint t = i / (MM_KC / 4u), c4 = i % (MM_KC / 4u);
            float4 v = 0.0f;
            if (t0 + t < T) v = *(device const float4*)(x + (ulong)(t0 + t) * K + k0 + c4 * 4u);
            xs[(c4 * 4u + 0u) * MM_TOK + t] = v.x;
            xs[(c4 * 4u + 1u) * MM_TOK + t] = v.y;
            xs[(c4 * 4u + 2u) * MM_TOK + t] = v.z;
            xs[(c4 * 4u + 3u) * MM_TOK + t] = v.w;
        }
        {
            const uint k = k0 + dk, g = k / G, j0 = k % G;
            device const uint* gw = W + ((ulong)wrow * ng + g) * WPG;
            const float s = float(S[(ulong)wrow * ng + g]);
            for (uint j = 0; j < 32u; j++) wt[(dk + j) * MM_WLD + dr] = s * lut[code_dev<B, G>(gw, j0 + j)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll(8)
        for (uint k = 0; k < MM_KC; k++) {
            const float4 w4 = *(threadgroup const float4*)(wt + k * MM_WLD + rq * 4u);
            const float4 x4 = *(threadgroup const float4*)(xs + k * MM_TOK + tq * 4u);
            acc[0] = fma(w4, float4(x4.x), acc[0]);
            acc[1] = fma(w4, float4(x4.y), acc[1]);
            acc[2] = fma(w4, float4(x4.z), acc[2]);
            acc[3] = fma(w4, float4(x4.w), acc[3]);
        }
    }
    const uint r = row0 + rq * 4u;
    for (uint i = 0; i < 4u; i++) {
        const uint t = t0 + tq * 4u + i;
        if (t >= T) break;
        device float* yr = y + (ulong)t * N + r;
        for (uint c = 0; c < 4u; c++)
            if (r + c < N) yr[c] = acc[i][c];
    }
}
#endif

#define INST(B, G) \
    template [[host_name("qmv_b" #B "_g" #G)]] kernel void qmv<B, G>(QMV_ARGS); \
    template [[host_name("qmm_b" #B "_g" #G)]] kernel void qmm<B, G>(QMM_ARGS); \
    template [[host_name("embed_q_b" #B "_g" #G)]] kernel void embed_q<B, G>(EMB_ARGS);
#define INST_B(B) INST(B, 32) INST(B, 64) INST(B, 128)
INST_B(2) INST_B(3) INST_B(4) INST_B(5) INST_B(6) INST_B(7) INST_B(8)

// Sparse exact corrections ("super weights") on top of qmv/qmm output. One thread per
// (row-run, token): a run lists all exceptions of one row, so no two threads write the same y.
kernel void outlier_add(device const uint*  runs   [[buffer(0)]],
                        device const uint*  cols   [[buffer(1)]],
                        device const float* vals   [[buffer(2)]],
                        device const float* x      [[buffer(3)]],
                        device float*       y      [[buffer(4)]],
                        constant uint&      N      [[buffer(5)]],
                        constant uint&      K      [[buffer(6)]],
                        constant uint&      n_runs [[buffer(7)]],
                        constant uint&      n_tok  [[buffer(8)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= n_runs * n_tok) return;
    const uint ri = gid % n_runs, t = gid / n_runs;
    const uint row = runs[3 * ri], s = runs[3 * ri + 1], e = runs[3 * ri + 2];
    device const float* xt = x + (ulong)t * K;
    float acc = 0.0f;
    for (uint i = s; i < e; i++) acc += vals[i] * xt[cols[i]];
    y[(ulong)t * N + row] += acc;
}

// ------------------------------------------------------------------ dense half (verification)
kernel void mv_f16(device const half*  W [[buffer(0)]],
                   device const float* x [[buffer(1)]],
                   device float*       y [[buffer(2)]],
                   constant uint&      N [[buffer(3)]],
                   constant uint&      K [[buffer(4)]],
                   uint tg   [[threadgroup_position_in_grid]],
                   uint sg   [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]
                   SW_ARG) {
    const uint SW = SW_VAL;
    const uint row = tg * (TG / SW) + sg;
    if (row >= N) return;
    device const half4*  wr = (device const half4*)(W + (ulong)row * K);
    device const float4* xv = (device const float4*)x;
    float acc = 0.0f;
    for (uint i = lane; i < K / 4u; i += SW) acc += dot(float4(wr[i]), xv[i]);
    acc = simd_sum(acc);
    if (lane == 0) y[row] = acc;
}

kernel void embed_f16(device const half* W      [[buffer(0)]],
                      device const uint* tokens [[buffer(1)]],
                      device float*      out    [[buffer(2)]],
                      constant uint&     K      [[buffer(3)]],
                      constant uint&     pos0   [[buffer(4)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x < K) out[(ulong)gid.y * K + gid.x] = float(W[(ulong)tokens[pos0 + gid.y] * K + gid.x]);
}

// ------------------------------------------------------------------ elementwise / norms
// One threadgroup of TG threads per token row. y = x * rsqrt(mean(x^2) + eps) * w  (LLaMA RMSNorm)
kernel void rmsnorm(device const float* x   [[buffer(0)]],
                    device const float* w   [[buffer(1)]],
                    device float*       y   [[buffer(2)]],
                    constant uint&      n   [[buffer(3)]],
                    constant float&     eps [[buffer(4)]],
                    uint row  [[threadgroup_position_in_grid]],
                    uint tid  [[thread_index_in_threadgroup]],
                    uint sg   [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]
                    SW_ARG) {
    const uint NSG = TG / SW_VAL;
    x += (ulong)row * n;
    y += (ulong)row * n;
    threadgroup float part[RED_N];
    float ss = 0.0f;
    for (uint i = tid; i < n; i += TG) ss += x[i] * x[i];
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < NSG; i++) tot += part[i];
    const float r = precise::rsqrt(tot / float(n) + eps);
    for (uint i = tid; i < n; i += TG) y[i] = x[i] * r * w[i];
}

// RoPE (HF "rotate_half" layout: pairs (i, i + hd/2)) on q and k, then store k and v
// into the half KV cache. Token t of the batch sits at position pos0 + t.
// Grouped-query attention: q has n_heads heads, k / v / the cache have n_kv heads
// (n_kv == n_heads for plain multi-head attention, e.g. LLaMA 1/2).
// One thread per (token, q head, i < hd/2); threads of heads h < n_kv also handle k and v.
kernel void rope_cache(device float*       q       [[buffer(0)]],
                       device const float* k       [[buffer(1)]],
                       device const float* v       [[buffer(2)]],
                       device half*        kc      [[buffer(3)]],
                       device half*        vc      [[buffer(4)]],
                       constant uint&      pos0    [[buffer(5)]],
                       constant uint&      n_heads [[buffer(6)]],
                       constant uint&      hd      [[buffer(7)]],
                       constant float&     theta   [[buffer(8)]],
                       constant uint&      n_tok   [[buffer(9)]],
                       constant uint&      n_kv    [[buffer(10)]],
                       uint gid [[thread_position_in_grid]]) {
    const uint hh = hd / 2u;
    const uint per_tok = n_heads * hh;
    if (gid >= n_tok * per_tok) return;
    const uint t = gid / per_tok;
    const uint pos = pos0 + t;
    const uint kvd = n_kv * hd;
    q += (ulong)t * n_heads * hd;
    k += (ulong)t * kvd;
    v += (ulong)t * kvd;
    const uint h = (gid % per_tok) / hh, i = gid % hh;
    const float inv = 1.0f / precise::pow(theta, float(2u * i) / float(hd));
    const float ang = float(pos) * inv;
    const float c = precise::cos(ang), s = precise::sin(ang);
    const uint a = h * hd + i, b = a + hh;
    const float q0 = q[a], q1 = q[b];
    q[a] = q0 * c - q1 * s;
    q[b] = q1 * c + q0 * s;
    if (h >= n_kv) return;
    const float k0 = k[a], k1 = k[b];
    const ulong base = (ulong)pos * kvd;
    kc[base + a] = half(k0 * c - k1 * s);
    kc[base + b] = half(k1 * c + k0 * s);
    vc[base + a] = half(v[a]);
    vc[base + b] = half(v[b]);
}

// Causal attention. Token t of the batch (position pos0 + t) attends to positions 0..pos0+t.
// One threadgroup per (q head, token). q head h reads cache head h / (n_heads / n_kv) (GQA).
kernel void attention(device const float* q       [[buffer(0)]],
                      device const half*  kc      [[buffer(1)]],
                      device const half*  vc      [[buffer(2)]],
                      device float*       out     [[buffer(3)]],
                      constant uint&      pos0    [[buffer(4)]],
                      constant uint&      n_heads [[buffer(5)]],
                      constant uint&      hd      [[buffer(6)]],
                      constant uint&      n_kv    [[buffer(7)]],
                      uint2 tgp [[threadgroup_position_in_grid]],
                      uint tid  [[thread_index_in_threadgroup]],
                      uint sg   [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]
                      SW_ARG) {
    const uint NSG = TG / SW_VAL;
    threadgroup float sc[MAX_CTX];
    threadgroup float red[RED_N];
    const uint h = tgp.x;
    const uint dim = n_heads * hd;
    const uint kvd = n_kv * hd;
    const uint kvo = (h / (n_heads / n_kv)) * hd;   // this head's offset in a cache row
    const uint n_pos = pos0 + tgp.y + 1u;
    q += (ulong)tgp.y * dim;
    out += (ulong)tgp.y * dim;
    const float scale = precise::rsqrt(float(hd));
    device const float4* q4 = (device const float4*)(q + h * hd);
    float mx = -INFINITY;
    for (uint p = tid; p < n_pos; p += TG) {
        device const half4* k4 = (device const half4*)(kc + (ulong)p * kvd + kvo);
        float d = 0.0f;
        for (uint i = 0; i < hd / 4u; i++) d += dot(q4[i], float4(k4[i]));
        d *= scale;
        sc[p] = d;
        mx = max(mx, d);
    }
    mx = simd_max(mx);
    if (lane == 0) red[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = red[0];
    for (uint i = 1; i < NSG; i++) mx = max(mx, red[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint p = tid; p < n_pos; p += TG) {
        const float e = precise::exp(sc[p] - mx);
        sc[p] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    if (lane == 0) red[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < NSG; i++) tot += red[i];
    const float inv = 1.0f / tot;
    for (uint d = tid; d < hd; d += TG) {
        float o = 0.0f;
        for (uint p = 0; p < n_pos; p++) o += sc[p] * float(vc[(ulong)p * kvd + kvo + d]);
        out[h * hd + d] = o * inv;
    }
}

// Split ("flash-decoding") attention, part 1. The positions a query token attends to are cut into
// chunks of `chunk` (<= ATT_CHUNK_MAX); one threadgroup of ATT_TG threads per (q head, token, chunk)
// computes, for its chunk only, the max score m, the sum l of exp(score - m) and the unnormalised
// output o = sum exp(score - m) * v. Far more threadgroups than the single-pass kernel (one per
// head and token), which matters for decode with few heads (GQA) and long contexts.
// Partials: po[((t * n_heads + h) * n_split + s) * hd + d], pml[2 * (same index)] = (m, l);
// chunks past a token's last position write m = -inf and are skipped by attn_combine.
#define ATT_TG 128u
#define ATT_CHUNK_MAX 128u
kernel void attn_split(device const float* q       [[buffer(0)]],
                       device const half*  kc      [[buffer(1)]],
                       device const half*  vc      [[buffer(2)]],
                       device float*       po      [[buffer(3)]],
                       device float*       pml     [[buffer(4)]],
                       constant uint&      pos0    [[buffer(5)]],
                       constant uint&      n_heads [[buffer(6)]],
                       constant uint&      hd      [[buffer(7)]],
                       constant uint&      n_kv    [[buffer(8)]],
                       constant uint&      chunk   [[buffer(9)]],
                       constant uint&      n_split [[buffer(10)]],
                       uint3 tgp [[threadgroup_position_in_grid]],
                       uint tid  [[thread_index_in_threadgroup]],
                       uint sg   [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]
                       SW_ARG) {
    const uint NSG = ATT_TG / SW_VAL;
    threadgroup float sc[ATT_CHUNK_MAX];
    threadgroup float red[RED_N];
    const uint h = tgp.x, t = tgp.y, s = tgp.z;
    const uint dim = n_heads * hd, kvd = n_kv * hd;
    const uint kvo = (h / (n_heads / n_kv)) * hd;
    const uint n_pos = pos0 + t + 1u;
    const ulong pi = ((ulong)t * n_heads + h) * n_split + s;
    const uint p0 = s * chunk;
    if (p0 >= n_pos) {   // nothing to attend to in this chunk (uniform for the threadgroup)
        if (tid == 0) { pml[2 * pi] = -INFINITY; pml[2 * pi + 1] = 0.0f; }
        return;
    }
    const uint np = min(chunk, n_pos - p0);
    const float scale = precise::rsqrt(float(hd));
    device const float4* q4 = (device const float4*)(q + (ulong)t * dim + h * hd);
    // scores: one simdgroup per position, its lanes split the head dimension (coalesced key reads)
    for (uint j = sg; j < np; j += NSG) {
        device const half4* k4 = (device const half4*)(kc + (ulong)(p0 + j) * kvd + kvo);
        float d = 0.0f;
        for (uint i = lane; i < hd / 4u; i += SW_VAL) d += dot(q4[i], float4(k4[i]));
        d = simd_sum(d);
        if (lane == 0) sc[j] = d * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -INFINITY;
    for (uint j = tid; j < np; j += ATT_TG) mx = max(mx, sc[j]);
    mx = simd_max(mx);
    if (lane == 0) red[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = red[0];
    for (uint i = 1; i < NSG; i++) mx = max(mx, red[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint j = tid; j < np; j += ATT_TG) {
        const float e = precise::exp(sc[j] - mx);
        sc[j] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    if (lane == 0) red[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < NSG; i++) tot += red[i];
    for (uint d = tid; d < hd; d += ATT_TG) {
        float o = 0.0f;
        for (uint j = 0; j < np; j++) o += sc[j] * float(vc[(ulong)(p0 + j) * kvd + kvo + d]);
        po[pi * hd + d] = o;
    }
    if (tid == 0) { pml[2 * pi] = mx; pml[2 * pi + 1] = tot; }
}

// Split attention, part 2: merge the chunks of one (q head, token):
// M = max m_s, L = sum l_s e^(m_s - M), out = sum o_s e^(m_s - M) / L. One thread per output dim.
kernel void attn_combine(device const float* po      [[buffer(0)]],
                         device const float* pml     [[buffer(1)]],
                         device float*       out     [[buffer(2)]],
                         constant uint&      n_heads [[buffer(3)]],
                         constant uint&      hd      [[buffer(4)]],
                         constant uint&      n_split [[buffer(5)]],
                         uint2 tgp [[threadgroup_position_in_grid]],
                         uint tid  [[thread_index_in_threadgroup]]) {
    const uint h = tgp.x, t = tgp.y;
    const ulong pi0 = ((ulong)t * n_heads + h) * n_split;
    float M = -INFINITY;
    for (uint s = 0; s < n_split; s++) M = max(M, pml[2 * (pi0 + s)]);
    float L = 0.0f;
    for (uint s = 0; s < n_split; s++) {
        const float m = pml[2 * (pi0 + s)];
        if (m != -INFINITY) L += pml[2 * (pi0 + s) + 1] * precise::exp(m - M);
    }
    const float inv = 1.0f / L;
    for (uint d = tid; d < hd; d += ATT_TG) {
        float o = 0.0f;
        for (uint s = 0; s < n_split; s++) {
            const float m = pml[2 * (pi0 + s)];
            if (m != -INFINITY) o += po[(pi0 + s) * hd + d] * precise::exp(m - M);
        }
        out[(ulong)t * n_heads * hd + h * hd + d] = o * inv;
    }
}

// g = silu(g) * u   (LLaMA SwiGLU)
kernel void silu_mul(device float* g [[buffer(0)]], device const float* u [[buffer(1)]],
                     constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) { const float a = g[i]; g[i] = a / (1.0f + precise::exp(-a)) * u[i]; }
}

// y[t, i] += b[i]   (linear-layer bias, rows of length n)
kernel void add_bias(device float* y [[buffer(0)]], device const float* b [[buffer(1)]],
                     constant uint& n [[buffer(2)]], constant uint& total [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < total) y[i] += b[i % n];
}

// x += y
kernel void add_inplace(device float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                        constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) x[i] += y[i];
}

// Memory-bandwidth probe (the roofline every mat x vec is measured against).
kernel void bw_read(device const float4* a  [[buffer(0)]],
                    device float*        o  [[buffer(1)]],
                    constant uint&       n4 [[buffer(2)]],
                    uint gid [[thread_position_in_grid]],
                    uint gsz [[threads_per_grid]]) {
    float4 s = 0.0f;
    for (uint i = gid; i < n4; i += gsz) s += a[i];
    if (s.x == 1234.5f) o[0] = s.y;
}
