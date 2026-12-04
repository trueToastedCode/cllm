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
            assert!(e < 1e-5, "qmv b{bits} g{group}: rel err {e:e}");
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
        for pos in 0..3 {
            let out = gpu.alloc(cols * 4);
            let mut c = gpu.cmd();
            ops::embed(&gpu, &mut c, &wt, &tokens, pos, &out);
            c.finish();
            let mut want = vec![0f32; cols];
            q.decode_row(tokens.slice::<u32>()[pos] as usize, &mut want);
            assert_eq!(out.slice::<f32>(), &want[..], "embed b{bits} pos {pos}");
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
    let (xb, gw, y) = (gpu.upload(&x), Weight::from_f32(&gpu, &g), gpu.alloc(dim * 4));
    let mut c = gpu.cmd();
    ops::rmsnorm(&gpu, &mut c, &xb, &gw, &y, dim, eps);
    c.finish();
    assert!(cpu::rel_err(y.slice::<f32>(), &cpu::rmsnorm(&x, &g, eps)) < 1e-6, "rmsnorm");

    // rope + cache + attention over several positions
    let ctx = 37;
    let (kc, vc) = (gpu.alloc(ctx * dim * 2), gpu.alloc(ctx * dim * 2));
    let (qb, kb, vb, out) = (gpu.alloc(dim * 4), gpu.alloc(dim * 4), gpu.alloc(dim * 4), gpu.alloc(dim * 4));
    let (mut keys, mut vals) = (Vec::new(), Vec::new());
    for pos in 0..ctx {
        let (mut q, mut k, v) = (r.vec(dim, 1.0), r.vec(dim, 1.0), r.vec(dim, 1.0));
        qb.slice_mut::<f32>().copy_from_slice(&q);
        kb.slice_mut::<f32>().copy_from_slice(&k);
        vb.slice_mut::<f32>().copy_from_slice(&v);
        let mut c = gpu.cmd();
        ops::rope_cache(&gpu, &mut c, &qb, &kb, &vb, &kc, &vc, pos, n_heads, hd, 10000.0);
        ops::attention(&gpu, &mut c, &qb, &kc, &vc, &out, pos + 1, n_heads, hd);
        c.finish();
        cpu::rope(&mut q, pos, n_heads, hd, 10000.0);
        cpu::rope(&mut k, pos, n_heads, hd, 10000.0);
        assert!(cpu::rel_err(qb.slice::<f32>(), &q) < 1e-5, "rope q pos {pos}");
        // the cache is half precision: compare against half-rounded k, v
        keys.push(k.iter().map(|&a| f16::from_f32(a).to_f32()).collect::<Vec<_>>());
        vals.push(v.iter().map(|&a| f16::from_f32(a).to_f32()).collect::<Vec<_>>());
        let want = cpu::attention(&q, &keys, &vals, n_heads, hd);
        let e = cpu::rel_err(out.slice::<f32>(), &want);
        assert!(e < 1e-4, "attention pos {pos}: {e:e}");
    }

    // silu_mul + add
    let (a, b) = (r.vec(1000, 2.0), r.vec(1000, 1.0));
    let (ab, bb) = (gpu.upload(&a), gpu.upload(&b));
    let mut c = gpu.cmd();
    ops::silu_mul(&gpu, &mut c, &ab, &bb, 1000);
    c.finish();
    assert!(cpu::rel_err(ab.slice::<f32>(), &cpu::silu_mul(&a, &b)) < 1e-6, "silu_mul");
}
