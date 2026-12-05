//! Straightforward CPU reference implementations (f64 accumulation). Slow on purpose:
//! they exist so every GPU kernel can be checked against obviously-correct code.

pub fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    (0..rows)
        .map(|r| w[r * cols..(r + 1) * cols].iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32)
        .collect()
}

pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / x.len() as f64;
    let r = 1.0 / (ms + eps as f64).sqrt();
    x.iter().zip(w).map(|(&v, &g)| (v as f64 * r * g as f64) as f32).collect()
}

/// HF rotate_half RoPE, in place.
pub fn rope(v: &mut [f32], pos: usize, n_heads: usize, hd: usize, theta: f32) {
    let hh = hd / 2;
    for h in 0..n_heads {
        for i in 0..hh {
            let inv = 1.0 / (theta as f64).powf(2.0 * i as f64 / hd as f64);
            let (s, c) = (pos as f64 * inv).sin_cos();
            let (a, b) = (h * hd + i, h * hd + i + hh);
            let (x0, x1) = (v[a] as f64, v[b] as f64);
            v[a] = (x0 * c - x1 * s) as f32;
            v[b] = (x1 * c + x0 * s) as f32;
        }
    }
}

/// Causal attention of one query over cached keys/values ([pos][n_heads*hd]).
pub fn attention(q: &[f32], keys: &[Vec<f32>], vals: &[Vec<f32>], n_heads: usize, hd: usize) -> Vec<f32> {
    attention_gqa(q, keys, vals, n_heads, n_heads, hd)
}

/// Grouped-query attention: q has n_heads heads, cached keys/values ([pos][n_kv*hd]) n_kv heads;
/// q head h uses kv head h / (n_heads / n_kv).
pub fn attention_gqa(q: &[f32], keys: &[Vec<f32>], vals: &[Vec<f32>], n_heads: usize, n_kv: usize, hd: usize) -> Vec<f32> {
    let mut out = vec![0f32; n_heads * hd];
    for h in 0..n_heads {
        let kh = h / (n_heads / n_kv);
        let s: Vec<f64> = keys
            .iter()
            .map(|k| (0..hd).map(|i| q[h * hd + i] as f64 * k[kh * hd + i] as f64).sum::<f64>() / (hd as f64).sqrt())
            .collect();
        let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
        let z: f64 = e.iter().sum();
        for d in 0..hd {
            out[h * hd + d] = (e.iter().zip(vals).map(|(p, v)| p * v[kh * hd + d] as f64).sum::<f64>() / z) as f32;
        }
    }
    out
}

pub fn silu_mul(g: &[f32], u: &[f32]) -> Vec<f32> {
    g.iter().zip(u).map(|(&a, &b)| (a as f64 / (1.0 + (-a as f64).exp()) * b as f64) as f32).collect()
}

/// ||a - b|| / ||b||
pub fn rel_err(a: &[f32], b: &[f32]) -> f64 {
    let e: f64 = a.iter().zip(b).map(|(&x, &y)| ((x - y) as f64).powi(2)).sum();
    let n: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum();
    (e / n.max(1e-300)).sqrt()
}
