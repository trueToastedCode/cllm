//! Every GPU kernel is checked against the CPU reference in `cllm::cpu`.
//! Run: cargo test --release -p cllm -- --test-threads=1

use cllm::cpu;
use cllm::gpu::Gpu;
use cllm::ops::{self, Weight};
use cllm::quant::{self, Codebook, QParams};
use half::f16;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let (a, b) = (self.next().max(1e-7), self.next());
        (-2.0 * a.ln()).sqrt() * (6.283_185 * b).cos()
    }
    fn vec(&mut self, n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|_| self.normal() * s).collect()
    }
}

#[test]
fn pack_roundtrip_all_widths() {
    let mut r = Rng(7);
    for bits in 1..=8u32 {
        for group in [32usize, 64, 128] {
            let codes: Vec<u8> = (0..group).map(|_| ((r.next() * 256.0) as u32 % (1 << bits)) as u8).collect();
            let mut w = vec![0u32; group * bits as usize / 32];
            quant::pack(&codes, bits, &mut w);
            for (j, &c) in codes.iter().enumerate() {
                assert_eq!(quant::unpack(&w, bits, j), c as u32, "bits {bits} group {group} j {j}");
            }
        }
    }
}

#[test]
fn quantizer_quality_on_gaussian() {
    let mut r = Rng(3);
    let (rows, cols) = (64, 1024);
    let w = r.vec(rows * cols, 0.02);
    for (bits, min_db) in [(2u32, 8.5), (3, 14.0), (4, 19.5), (6, 30.0), (8, 40.0)] {
        let q = quant::quantize(&w, rows, cols, QParams { bits, group: 64, codebook: Codebook::Km });
        let (db, _) = quant::sqnr(&w, &q);
        println!("bits {bits}: {db:.2} dB, {:.3} bits/weight", q.bits_per_weight());
        assert!(db > min_db, "bits {bits}: SQNR {db:.2} dB < {min_db}");
    }
}

#[test]
fn qmv_matches_cpu_all_formats() {
    let gpu = Gpu::new();
    let mut r = Rng(11);
    let (rows, cols) = (100, 512); // rows deliberately not a multiple of 8
    let w = r.vec(rows * cols, 0.05);
    let x = r.vec(cols, 1.0);
    let xb = gpu.upload(&x);
    println!("{}", gpu.info());
    let mut bad = Vec::new();
    for bits in 2..=8u32 {
        for group in [32u32, 64, 128] {
            let q = quant::quantize(&w, rows, cols, QParams { bits, group, codebook: Codebook::Km });
            let want = cpu::matvec(&q.decode(), rows, cols, &x);
            let wt = Weight::from_qtensor(&gpu, &q);
            let y = gpu.alloc(rows * 4);
            let mut c = gpu.cmd();
            ops::matvec(&gpu, &mut c, &wt, &xb, &y, 0);
            c.finish();
            let e = cpu::rel_err(y.slice::<f32>(), &want);
            if e >= 1e-5 {
                bad.push(format!("b{bits} g{group}: {e:.2e}"));
            }
        }
    }
    assert!(bad.is_empty(), "qmv rel err >= 1e-5: {}", bad.join(", "));
}

#[test]
fn qmm_batched_matches_cpu() {
    let gpu = Gpu::new();
    let mut r = Rng(17);
    let (rows, cols) = (96, 384);
    let w = r.vec(rows * cols, 0.05);
    for n_tok in [2usize, 5, 8, 13, 32] {
        let x = r.vec(n_tok * cols, 1.0);
        let xb = gpu.upload(&x);
        for (bits, group) in [(2u32, 64u32), (3, 64), (4, 32), (4, 64), (4, 128), (5, 64), (6, 64), (8, 64)] {
            let q = quant::quantize(&w, rows, cols, QParams { bits, group, codebook: Codebook::Km });
            let dq = q.decode();
            let wt = Weight::from_qtensor(&gpu, &q);
            let y = gpu.alloc(n_tok * rows * 4);
            let mut c = gpu.cmd();
            ops::matmul(&gpu, &mut c, &wt, &xb, 0, &y, 0, n_tok);
            c.finish();
            for t in 0..n_tok {
                let want = cpu::matvec(&dq, rows, cols, &x[t * cols..(t + 1) * cols]);
                let e = cpu::rel_err(&y.slice::<f32>()[t * rows..(t + 1) * rows], &want);
                assert!(e < 1e-5, "qmm b{bits} g{group} T={n_tok} t={t}: {e:e}");
            }
        }
    }
}

#[test]
fn super_weights_exact_and_kernels_match() {
    let gpu = Gpu::new();
    let mut r = Rng(23);
    let (rows, cols) = (64, 512);
    let mut w = r.vec(rows * cols, 0.02);
    // plant a few "super weights" (100 sigma), two in one row
    for &(i, v) in &[(5 * cols + 17, 2.4f32), (5 * cols + 300, -1.5), (40 * cols + 3, -2.0), (63 * cols + 511, 1.1)] {
        w[i] = v;
    }
    for bits in [3u32, 4] {
        let p = QParams { bits, group: 64, codebook: Codebook::Km };
        let q = quant::quantize_with_outliers(&w, rows, cols, p, 12.0, 1e-3);
        assert_eq!(q.outliers.len(), 4, "should catch exactly the planted outliers");
        let dq = q.decode();
        for &i in &[5 * cols + 17, 5 * cols + 300, 40 * cols + 3, 63 * cols + 511] {
            assert!((dq[i] - w[i]).abs() < 1e-6, "super weight {i} not exact: {} vs {}", dq[i], w[i]);
        }
        let plain = quant::quantize(&w, rows, cols, p);
        let (with, _) = quant::sqnr(&w, &q);
        let (without, _) = quant::sqnr(&w, &plain);
        println!("bits {bits}: SQNR {without:.2} dB -> {with:.2} dB with exceptions");
        assert!(with > without);
        let wt = Weight::from_qtensor(&gpu, &q);
        for n_tok in [1usize, 3] {
            let x = r.vec(n_tok * cols, 1.0);
            let (xb, y) = (gpu.upload(&x), gpu.alloc(n_tok * rows * 4));
            let mut c = gpu.cmd();
            ops::matmul(&gpu, &mut c, &wt, &xb, 0, &y, 0, n_tok);
            c.finish();
            for t in 0..n_tok {
                let want = cpu::matvec(&dq, rows, cols, &x[t * cols..(t + 1) * cols]);
                let e = cpu::rel_err(&y.slice::<f32>()[t * rows..(t + 1) * rows], &want);
                assert!(e < 1e-5, "outlier matmul b{bits} T={n_tok}: {e:e}");
            }
        }
    }
}

#[test]
fn embed_q_matches_decode() {
    let gpu = Gpu::new();
    let mut r = Rng(5);
    let (rows, cols) = (50, 256);
    let w = r.vec(rows * cols, 0.05);
    for bits in [3u32, 4, 6] {
        let q = quant::quantize(&w, rows, cols, QParams { bits, group: 64, codebook: Codebook::Nf });
        let wt = Weight::from_qtensor(&gpu, &q);
        let tokens = gpu.upload(&[0u32, 37, 49]);
        // batched: rows tokens[1], tokens[2] -> out[0], out[1]
        let out = gpu.alloc(2 * cols * 4);
        let mut c = gpu.cmd();
        ops::embed(&gpu, &mut c, &wt, &tokens, 1, 2, &out);
        c.finish();
        for t in 0..2 {
            let mut want = vec![0f32; cols];
            q.decode_row(tokens.slice::<u32>()[1 + t] as usize, &mut want);
            assert_eq!(&out.slice::<f32>()[t * cols..(t + 1) * cols], &want[..], "embed b{bits} t {t}");
        }
    }
}

#[test]
fn f16_matvec_and_embed() {
    let gpu = Gpu::new();
    let mut r = Rng(9);
    let (rows, cols) = (77, 256);
    let w: Vec<f16> = r.vec(rows * cols, 0.05).iter().map(|&v| f16::from_f32(v)).collect();
    let wf: Vec<f32> = w.iter().map(|v| v.to_f32()).collect();
    let x = r.vec(cols, 1.0);
    let wt = Weight::from_f16(&gpu, rows, cols, &w);
    let (xb, y) = (gpu.upload(&x), gpu.alloc(rows * 4));
    let mut c = gpu.cmd();
    ops::matvec(&gpu, &mut c, &wt, &xb, &y, 0);
    c.finish();
    assert!(cpu::rel_err(y.slice::<f32>(), &cpu::matvec(&wf, rows, cols, &x)) < 1e-5);
}

#[test]
fn norm_rope_attention_silu_match_cpu() {
    let gpu = Gpu::new();
    let mut r = Rng(13);
    let (n_heads, hd) = (4usize, 128usize);
    let dim = n_heads * hd;
    let eps = 1e-5;

    // rmsnorm
    let x = r.vec(dim, 2.0);
    let g = r.vec(dim, 1.0);
    let x2 = [x.clone(), r.vec(dim, 0.5)].concat(); // two rows
    let (xb, gw, y) = (gpu.upload(&x2), Weight::from_f32(&gpu, &g), gpu.alloc(2 * dim * 4));
    let mut c = gpu.cmd();
    ops::rmsnorm(&gpu, &mut c, &xb, 0, &gw, &y, 0, dim, eps, 2);
    c.finish();
    for t in 0..2 {
        let want = cpu::rmsnorm(&x2[t * dim..(t + 1) * dim], &g, eps);
        assert!(cpu::rel_err(&y.slice::<f32>()[t * dim..(t + 1) * dim], &want) < 1e-6, "rmsnorm row {t}");
    }

    // rope + cache + attention: multi-head (LLaMA) and grouped-query (Qwen2-style) layouts
    rope_attention_case(&gpu, &mut r, 4, 4, 128);
    rope_attention_case(&gpu, &mut r, 8, 2, 128);

    // silu_mul + add
    let (a, b) = (r.vec(1000, 2.0), r.vec(1000, 1.0));
    let (ab, bb) = (gpu.upload(&a), gpu.upload(&b));
    let mut c = gpu.cmd();
    ops::silu_mul(&gpu, &mut c, &ab, &bb, 1000);
    c.finish();
    assert!(cpu::rel_err(ab.slice::<f32>(), &cpu::silu_mul(&a, &b)) < 1e-6, "silu_mul");
}

/// Positions 0..ctx processed in uneven batches (1, 3, 5, ...); q has n_heads heads, k/v n_kv.
/// LLaMA-style theta for multi-head, Qwen2-style (1e6) for grouped-query.
fn rope_attention_case(gpu: &Gpu, r: &mut Rng, n_heads: usize, n_kv: usize, hd: usize) {
    let dim = n_heads * hd;
    let theta = if n_kv == n_heads { 10000.0 } else { 1_000_000.0 };
    let ctx = 37;
    let kvd = n_kv * hd;
    let (kc, vc) = (gpu.alloc(ctx * kvd * 2), gpu.alloc(ctx * kvd * 2));
    let (qb, kb, vb, out) = (gpu.alloc(8 * dim * 4), gpu.alloc(8 * kvd * 4), gpu.alloc(8 * kvd * 4), gpu.alloc(8 * dim * 4));
    // the split ("flash-decoding") kernels with small chunks: up to 5 chunks over the 37 positions
    let (out_split, scratch) = (gpu.alloc(8 * dim * 4), ops::AttnScratch::full(gpu, n_heads, hd, 8));
    let (mut keys, mut vals) = (Vec::new(), Vec::new());
    let mut pos0 = 0;
    let mut n = 1;
    while pos0 < ctx {
        let nt = n.min(ctx - pos0).min(8);
        let (mut q, mut k, v) = (r.vec(nt * dim, 1.0), r.vec(nt * kvd, 1.0), r.vec(nt * kvd, 1.0));
        qb.slice_mut::<f32>()[..nt * dim].copy_from_slice(&q);
        kb.slice_mut::<f32>()[..nt * kvd].copy_from_slice(&k);
        vb.slice_mut::<f32>()[..nt * kvd].copy_from_slice(&v);
        let mut c = gpu.cmd();
        ops::rope_cache(gpu, &mut c, &qb, &kb, &vb, &kc, &vc, pos0, nt, n_heads, n_kv, hd, theta);
        ops::attention_chunked(gpu, &mut c, &qb, &kc, &vc, &out, pos0, nt, n_heads, n_kv, hd, &scratch, 0);
        ops::attention_chunked(gpu, &mut c, &qb, &kc, &vc, &out_split, pos0, nt, n_heads, n_kv, hd, &scratch, 8);
        c.finish();
        for t in 0..nt {
            let pos = pos0 + t;
            let qs = &mut q[t * dim..(t + 1) * dim];
            cpu::rope(qs, pos, n_heads, hd, theta);
            cpu::rope(&mut k[t * kvd..(t + 1) * kvd], pos, n_kv, hd, theta);
            assert!(cpu::rel_err(&qb.slice::<f32>()[t * dim..(t + 1) * dim], qs) < 1e-5, "rope q heads {n_heads}/{n_kv} pos {pos}");
            // the cache is half precision: compare against half-rounded k, v
            keys.push(k[t * kvd..(t + 1) * kvd].iter().map(|&a| f16::from_f32(a).to_f32()).collect::<Vec<_>>());
            vals.push(v[t * kvd..(t + 1) * kvd].iter().map(|&a| f16::from_f32(a).to_f32()).collect::<Vec<_>>());
        }
        for t in 0..nt {
            // token t may only see positions <= pos0 + t (causal)
            let want = cpu::attention_gqa(&q[t * dim..(t + 1) * dim], &keys[..pos0 + t + 1], &vals[..pos0 + t + 1], n_heads, n_kv, hd);
            let e = cpu::rel_err(&out.slice::<f32>()[t * dim..(t + 1) * dim], &want);
            assert!(e < 1e-4, "attention heads {n_heads}/{n_kv} pos {}: {e:e}", pos0 + t);
            let e = cpu::rel_err(&out_split.slice::<f32>()[t * dim..(t + 1) * dim], &want);
            assert!(e < 1e-4, "split attention heads {n_heads}/{n_kv} pos {}: {e:e}", pos0 + t);
        }
        pos0 += nt;
        n += 2;
    }
}

#[test]
fn add_bias_matches_cpu() {
    let gpu = Gpu::new();
    let mut r = Rng(29);
    let (n, n_tok) = (300, 3);
    let (y0, b) = (r.vec(n * n_tok, 1.0), r.vec(n, 1.0));
    let (yb, bw) = (gpu.upload(&y0), Weight::from_f32(&gpu, &b));
    let mut c = gpu.cmd();
    ops::add_bias(&gpu, &mut c, &yb, &bw, n, n_tok);
    c.finish();
    let want: Vec<f32> = y0.iter().enumerate().map(|(i, &v)| v + b[i % n]).collect();
    assert_eq!(yb.slice::<f32>(), &want[..]);
}
