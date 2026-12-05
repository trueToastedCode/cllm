// cllm Metal kernels. Compiled at runtime from source (no Xcode needed).
// Conventions: activations are float32, KV cache is half, weights are our compressed format
// ("q": per-group half scale + bits-wide codebook indices packed LSB-first in uint32 words)
// or dense half for verification runs.
#include <metal_stdlib>
using namespace metal;

#define TG 256u          // threads per threadgroup for most kernels
#define MAX_CTX 4096u    // attention scratch (threadgroup memory: 16 KiB)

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
// y[N] = W[N,K] . x[K], W in our format. Each simdgroup (32 threads) computes R rows
// (R = 4/2/1 depending on words per group, to bound register use); 8 simdgroups per
// threadgroup. Lane l handles groups l, l+32, ...; every x value it loads is reused for all
// R rows (x traffic / R). Packed words are loaded as uint4 when possible. The codebook lives
// in threadgroup memory; the group scale is applied once per group to the partial dot product.
// Host side must use the same R: see ops::qmv_rows_per_simdgroup.
template<uint WPG> constexpr uint qmv_r() { return WPG <= 8u ? 4u : (WPG <= 16u ? 2u : 1u); }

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
    uint tid  [[thread_index_in_threadgroup]]

template<uint B, uint G>
kernel void qmv(QMV_ARGS) {
    constexpr uint NL = 1u << B;
    constexpr uint WPG = G * B / 32u;
    threadgroup float lut[NL];
    for (uint i = tid; i < NL; i += TG) lut[i] = float(CB[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint R = qmv_r<WPG>();
    const uint row0 = (tg * (TG / 32u) + sg) * R;
    if (row0 >= N) return;
    const uint ng = K / G;
    uint rr[R];
    for (uint r = 0; r < R; r++) rr[r] = min(row0 + r, N - 1u);  // clamp: tail rows discarded
    float acc[R];
    for (uint r = 0; r < R; r++) acc[r] = 0.0f;
    for (uint g = lane; g < ng; g += 32u) {
        uint w[R][WPG];
        for (uint r = 0; r < R; r++) {
            device const uint* wr = W + ((ulong)rr[r] * ng + g) * WPG;
            load_words<WPG>(wr, w[r]);
        }
        device const float4* xv = (device const float4*)(x + g * G);
        float part[R];
        for (uint r = 0; r < R; r++) part[r] = 0.0f;
        #pragma unroll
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
// y[T,N] = x[T,K] . W[N,K]^T for a block of up to TB tokens: weights are read and decoded ONCE
// per token block (instead of once per token), which is what makes prompt processing fast.
// Same row/lane layout as qmv; threadgroup grid = (row blocks, token blocks).
#define QMM_TB 8u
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

template<uint B, uint G>
kernel void qmm(QMM_ARGS) {
    constexpr uint NL = 1u << B;
    constexpr uint WPG = G * B / 32u;
    constexpr uint R = qmv_r<WPG>();
    threadgroup float lut[NL];
    for (uint i = tid; i < NL; i += TG) lut[i] = float(CB[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row0 = (tg.x * (TG / 32u) + sg) * R;
    const uint t0 = tg.y * QMM_TB;
    if (row0 >= N) return;
    const uint ng = K / G;
    uint rr[R];
    for (uint r = 0; r < R; r++) rr[r] = min(row0 + r, N - 1u);
    device const float* xt[QMM_TB];
    for (uint t = 0; t < QMM_TB; t++) xt[t] = x + (ulong)min(t0 + t, T - 1u) * K;
    float acc[R][QMM_TB];
    for (uint r = 0; r < R; r++) for (uint t = 0; t < QMM_TB; t++) acc[r][t] = 0.0f;
    for (uint g = lane; g < ng; g += 32u) {
        uint w[R][WPG];
        for (uint r = 0; r < R; r++) {
            load_words<WPG>(W + ((ulong)rr[r] * ng + g) * WPG, w[r]);
        }
        float part[R][QMM_TB];
        for (uint r = 0; r < R; r++) for (uint t = 0; t < QMM_TB; t++) part[r][t] = 0.0f;
        for (uint j = 0; j < G; j += 4u) {
            float4 v[R];
            for (uint r = 0; r < R; r++)
                v[r] = float4(lut[get_code<B, G>(w[r], j)], lut[get_code<B, G>(w[r], j + 1u)],
                              lut[get_code<B, G>(w[r], j + 2u)], lut[get_code<B, G>(w[r], j + 3u)]);
            for (uint t = 0; t < QMM_TB; t++) {
                const float4 xx = *(device const float4*)(xt[t] + g * G + j);
                for (uint r = 0; r < R; r++) part[r][t] += dot(v[r], xx);
            }
        }
        for (uint r = 0; r < R; r++) {
            const float s = float(S[(ulong)rr[r] * ng + g]);
            for (uint t = 0; t < QMM_TB; t++) acc[r][t] += part[r][t] * s;
        }
    }
    for (uint r = 0; r < R; r++) {
        for (uint t = 0; t < QMM_TB; t++) {
            const float s = simd_sum(acc[r][t]);
            if (lane == 0 && row0 + r < N && t0 + t < T) y[(ulong)(t0 + t) * N + row0 + r] = s;
        }
    }
}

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
                   uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg * (TG / 32u) + sg;
    if (row >= N) return;
    device const half4*  wr = (device const half4*)(W + (ulong)row * K);
    device const float4* xv = (device const float4*)x;
    float acc = 0.0f;
    for (uint i = lane; i < K / 4u; i += 32u) acc += dot(float4(wr[i]), xv[i]);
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
                    uint lane [[thread_index_in_simdgroup]]) {
    x += (ulong)row * n;
    y += (ulong)row * n;
    threadgroup float part[TG / 32u];
    float ss = 0.0f;
    for (uint i = tid; i < n; i += TG) ss += x[i] * x[i];
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < TG / 32u; i++) tot += part[i];
    const float r = precise::rsqrt(tot / float(n) + eps);
    for (uint i = tid; i < n; i += TG) y[i] = x[i] * r * w[i];
}

// RoPE (HF "rotate_half" layout: pairs (i, i + hd/2)) on q and k, then store k and v
// into the half KV cache. Token t of the batch sits at position pos0 + t.
// One thread per (token, head, i < hd/2).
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
                       uint gid [[thread_position_in_grid]]) {
    const uint hh = hd / 2u;
    const uint per_tok = n_heads * hh;
    if (gid >= n_tok * per_tok) return;
    const uint t = gid / per_tok;
    const uint pos = pos0 + t;
    q += (ulong)t * n_heads * hd;
    k += (ulong)t * n_heads * hd;
    v += (ulong)t * n_heads * hd;
    const uint h = (gid % per_tok) / hh, i = gid % hh;
    const float inv = 1.0f / precise::pow(theta, float(2u * i) / float(hd));
    const float ang = float(pos) * inv;
    const float c = precise::cos(ang), s = precise::sin(ang);
    const uint a = h * hd + i, b = a + hh;
    const float q0 = q[a], q1 = q[b];
    q[a] = q0 * c - q1 * s;
    q[b] = q1 * c + q0 * s;
    const float k0 = k[a], k1 = k[b];
    const ulong base = (ulong)pos * n_heads * hd;
    kc[base + a] = half(k0 * c - k1 * s);
    kc[base + b] = half(k1 * c + k0 * s);
    vc[base + a] = half(v[a]);
    vc[base + b] = half(v[b]);
}

// Causal attention. Token t of the batch (position pos0 + t) attends to positions 0..pos0+t.
// One threadgroup per (head, token).
kernel void attention(device const float* q       [[buffer(0)]],
                      device const half*  kc      [[buffer(1)]],
                      device const half*  vc      [[buffer(2)]],
                      device float*       out     [[buffer(3)]],
                      constant uint&      pos0    [[buffer(4)]],
                      constant uint&      n_heads [[buffer(5)]],
                      constant uint&      hd      [[buffer(6)]],
                      uint2 tgp [[threadgroup_position_in_grid]],
                      uint tid  [[thread_index_in_threadgroup]],
                      uint sg   [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sc[MAX_CTX];
    threadgroup float red[TG / 32u];
    const uint h = tgp.x;
    const uint dim = n_heads * hd;
    const uint n_pos = pos0 + tgp.y + 1u;
    q += (ulong)tgp.y * dim;
    out += (ulong)tgp.y * dim;
    const float scale = precise::rsqrt(float(hd));
    device const float4* q4 = (device const float4*)(q + h * hd);
    float mx = -INFINITY;
    for (uint p = tid; p < n_pos; p += TG) {
        device const half4* k4 = (device const half4*)(kc + (ulong)p * dim + h * hd);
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
    for (uint i = 1; i < TG / 32u; i++) mx = max(mx, red[i]);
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
    for (uint i = 0; i < TG / 32u; i++) tot += red[i];
    const float inv = 1.0f / tot;
    for (uint d = tid; d < hd; d += TG) {
        float o = 0.0f;
        for (uint p = 0; p < n_pos; p++) o += sc[p] * float(vc[(ulong)p * dim + h * hd + d]);
        out[h * hd + d] = o * inv;
    }
}

// g = silu(g) * u   (LLaMA SwiGLU)
kernel void silu_mul(device float* g [[buffer(0)]], device const float* u [[buffer(1)]],
                     constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) { const float a = g[i]; g[i] = a / (1.0f + precise::exp(-a)) * u[i]; }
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
