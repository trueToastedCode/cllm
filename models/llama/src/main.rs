//! cllm-llama: a program that runs exactly one architecture — LLaMA 1/2 (incl. Vicuna, LLaVA's LM).
//! Everything model-specific lives in this file; all building blocks come from the `cllm` framework.
//!
//! Commands:
//!   info     -m FILE                         model + GPU summary
//!   run      -m FILE -p TEXT [-n 128] [--temp 0] [--raw] [--ctx 1024]   generate text + speed stats
//!   bench    -m FILE [--tokens 32]           bandwidth roofline, per-kernel GB/s, decode tok/s
//!   eval     -m FILE --tokens 1,2,3 | --tokens-file F  --out LOGITS   logits for verification
//!   tokenize -m FILE -p TEXT                 token ids as JSON

use cllm::bench::{self, gb, median, M1_PEAK_GBS};
use cllm::format::ModelFile;
use cllm::gpu::{Buf, Cmd, Gpu};
use cllm::ops::{self, Weight};
use cllm::sampler::Sampler;
use cllm::tokenizer::Tokenizer;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::Write;
use std::time::Instant;

// ------------------------------------------------------------------------------- the model

struct Cfg {
    dim: usize,
    n_layers: usize,
    n_heads: usize,
    hd: usize,
    ffn: usize,
    vocab: usize,
    eps: f32,
    theta: f32,
}

impl Cfg {
    fn from(v: &Value) -> Cfg {
        let g = |k: &str| v[k].as_u64().unwrap_or_else(|| panic!("config.{k} missing")) as usize;
        let (dim, n_heads) = (g("hidden_size"), g("num_attention_heads"));
        let kvh = v["num_key_value_heads"].as_u64().map(|x| x as usize).unwrap_or(n_heads);
        assert_eq!(kvh, n_heads, "grouped-query attention is not implemented yet");
        Cfg {
            dim,
            n_layers: g("num_hidden_layers"),
            n_heads,
            hd: dim / n_heads,
            ffn: g("intermediate_size"),
            vocab: g("vocab_size"),
            eps: v["rms_norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            theta: v["rope_theta"].as_f64().unwrap_or(10000.0) as f32,
        }
    }
}

struct Layer {
    attn_norm: Weight,
    wq: Weight,
    wk: Weight,
    wv: Weight,
    wo: Weight,
    ffn_norm: Weight,
    gate: Weight,
    up: Weight,
    down: Weight,
}

struct Acts {
    x: Buf,
    xb: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    att: Buf,
    ao: Buf,
    hb: Buf,
    hb2: Buf,
}

struct Llama {
    gpu: Gpu,
    cfg: Cfg,
    tok: Tokenizer,
    embed: Weight,
    layers: Vec<Layer>,
    norm: Weight,
    head: Weight,
    a: Acts,
    kc: Vec<Buf>,
    vc: Vec<Buf>,
    tokens: Buf,
    logits: Buf,
    ctx: usize,
    mf: ModelFile, // last: weight buffers point into this mmap
}

impl Llama {
    fn load(path: &str, ctx: usize) -> Llama {
        let t = Instant::now();
        let mf = ModelFile::open(path).unwrap_or_else(|e| die(&e));
        let gpu = Gpu::new();
        let cfg = Cfg::from(&mf.index.config);
        let tok = Tokenizer::from_json(&mf.index.tokenizer).unwrap_or_else(|e| die(&e));
        let ctx = ctx.min(ops::MAX_CTX);
        let w = |n: &str| Weight::from_file(&gpu, &mf, n);
        let layers = (0..cfg.n_layers)
            .map(|i| {
                let p = |s: &str| w(&format!("model.layers.{i}.{s}.weight"));
                Layer {
                    attn_norm: p("input_layernorm"),
                    wq: p("self_attn.q_proj"),
                    wk: p("self_attn.k_proj"),
                    wv: p("self_attn.v_proj"),
                    wo: p("self_attn.o_proj"),
                    ffn_norm: p("post_attention_layernorm"),
                    gate: p("mlp.gate_proj"),
                    up: p("mlp.up_proj"),
                    down: p("mlp.down_proj"),
                }
            })
            .collect();
        let (embed, norm, head) = (w("model.embed_tokens.weight"), w("model.norm.weight"), w("lm_head.weight"));
        let f = |n: usize| gpu.alloc(n * 4);
        let a = Acts { x: f(cfg.dim), xb: f(cfg.dim), q: f(cfg.dim), k: f(cfg.dim), v: f(cfg.dim), att: f(cfg.dim), ao: f(cfg.dim), hb: f(cfg.ffn), hb2: f(cfg.ffn) };
        let kc = (0..cfg.n_layers).map(|_| gpu.alloc(ctx * cfg.dim * 2)).collect();
        let vc = (0..cfg.n_layers).map(|_| gpu.alloc(ctx * cfg.dim * 2)).collect();
        let (tokens, logits) = (gpu.alloc(ctx * 4), gpu.alloc(cfg.vocab * 4));
        eprintln!("loaded {path} in {:.2}s  ({} layers, dim {}, {})", t.elapsed().as_secs_f64(), cfg.n_layers, cfg.dim, gpu.info());
        Llama { gpu, cfg, tok, embed, layers, norm, head, a, kc, vc, tokens, logits, ctx, mf }
    }

    /// Bytes of weights the GPU reads per generated token (the number that bounds speed).
    fn bytes_per_token(&self) -> usize {
        let l: usize = self.layers.iter().map(|l| [&l.attn_norm, &l.wq, &l.wk, &l.wv, &l.wo, &l.ffn_norm, &l.gate, &l.up, &l.down].iter().map(|w| w.bytes()).sum::<usize>()).sum();
        l + self.norm.bytes() + self.head.bytes() + self.embed.bytes() / self.cfg.vocab
    }

    fn kv_bytes(&self) -> usize {
        2 * self.cfg.n_layers * self.ctx * self.cfg.dim * 2
    }

    fn set_token(&self, pos: usize, id: u32) {
        self.tokens.slice_mut::<u32>()[pos] = id;
    }

    /// Record the full forward pass for the token at `pos` (its id must already be in `tokens`).
    /// If `logits` is given, the final norm + lm_head write there (at element offset).
    fn encode(&self, c: &mut Cmd, pos: usize, logits: Option<(&Buf, usize)>) {
        let (g, cf, a) = (&self.gpu, &self.cfg, &self.a);
        assert!(pos < self.ctx, "position {pos} exceeds context {}", self.ctx);
        ops::embed(g, c, &self.embed, &self.tokens, pos, &a.x);
        for (l, ly) in self.layers.iter().enumerate() {
            // attention block
            ops::rmsnorm(g, c, &a.x, &ly.attn_norm, &a.xb, cf.dim, cf.eps);
            ops::matvec(g, c, &ly.wq, &a.xb, &a.q, 0);
            ops::matvec(g, c, &ly.wk, &a.xb, &a.k, 0);
            ops::matvec(g, c, &ly.wv, &a.xb, &a.v, 0);
            ops::rope_cache(g, c, &a.q, &a.k, &a.v, &self.kc[l], &self.vc[l], pos, cf.n_heads, cf.hd, cf.theta);
            ops::attention(g, c, &a.q, &self.kc[l], &self.vc[l], &a.att, pos + 1, cf.n_heads, cf.hd);
            ops::matvec(g, c, &ly.wo, &a.att, &a.ao, 0);
            ops::add(g, c, &a.x, &a.ao, cf.dim);
            // feed-forward block (SwiGLU)
            ops::rmsnorm(g, c, &a.x, &ly.ffn_norm, &a.xb, cf.dim, cf.eps);
            ops::matvec(g, c, &ly.gate, &a.xb, &a.hb, 0);
            ops::matvec(g, c, &ly.up, &a.xb, &a.hb2, 0);
            ops::silu_mul(g, c, &a.hb, &a.hb2, cf.ffn);
            ops::matvec(g, c, &ly.down, &a.hb, &a.ao, 0);
            ops::add(g, c, &a.x, &a.ao, cf.dim);
        }
        if let Some((buf, off)) = logits {
            ops::rmsnorm(g, c, &a.x, &self.norm, &a.xb, cf.dim, cf.eps);
            ops::matvec(g, c, &self.head, &a.xb, buf, off);
        }
    }

    /// One decode step. Returns (wall seconds, GPU seconds).
    fn step(&self, pos: usize) -> (f64, f64) {
        let t = Instant::now();
        let mut c = self.gpu.cmd();
        self.encode(&mut c, pos, Some((&self.logits, 0)));
        let gs = c.finish();
        (t.elapsed().as_secs_f64(), gs)
    }

    /// Process prompt tokens [0, n) in one command buffer; logits of the last one.
    fn prefill(&self, ids: &[u32]) -> (f64, f64) {
        for (i, &t) in ids.iter().enumerate() {
            self.set_token(i, t);
        }
        let t = Instant::now();
        let mut c = self.gpu.cmd();
        for pos in 0..ids.len() {
            let last = pos + 1 == ids.len();
            self.encode(&mut c, pos, if last { Some((&self.logits, 0)) } else { None });
        }
        let gs = c.finish();
        (t.elapsed().as_secs_f64(), gs)
    }
}

// --------------------------------------------------------------------------------- commands

fn die(msg: &str) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(1)
}

struct Args {
    cmd: String,
    kv: HashMap<String, String>,
}

impl Args {
    fn parse() -> Args {
        let a: Vec<String> = std::env::args().skip(1).collect();
        let cmd = a.first().cloned().unwrap_or_default();
        let mut kv = HashMap::new();
        let mut i = 1;
        while i < a.len() {
            let k = a[i].trim_start_matches('-').to_string();
            if i + 1 < a.len() && !(a[i + 1].starts_with("--") || (a[i + 1].starts_with('-') && a[i + 1].len() == 2 && a[i + 1].chars().nth(1).unwrap().is_alphabetic())) {
                kv.insert(k, a[i + 1].clone());
                i += 2;
            } else {
                kv.insert(k, "true".into());
                i += 1;
            }
        }
        Args { cmd, kv }
    }
    fn get(&self, k: &str, short: &str) -> Option<&String> {
        self.kv.get(k).or_else(|| self.kv.get(short))
    }
    fn req(&self, k: &str, short: &str) -> String {
        self.get(k, short).cloned().unwrap_or_else(|| die(&format!("missing --{k}")))
    }
    fn num<T: std::str::FromStr>(&self, k: &str, short: &str, d: T) -> T {
        self.get(k, short).map(|v| v.parse().unwrap_or_else(|_| die(&format!("bad --{k}")))).unwrap_or(d)
    }
    fn flag(&self, k: &str) -> bool {
        self.kv.contains_key(k)
    }
}

const VICUNA_SYSTEM: &str = "A chat between a curious human and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the human's questions.";

fn cmd_run(a: &Args) {
    let m = Llama::load(&a.req("model", "m"), a.num("ctx", "c", 1024));
    let prompt = a.req("prompt", "p");
    let n: usize = a.num("n", "n", 128);
    let text = if a.flag("raw") { prompt.clone() } else { format!("{VICUNA_SYSTEM} USER: {prompt} ASSISTANT:") };
    let ids = m.tok.encode(&text, true);
    if ids.len() + n > m.ctx {
        die(&format!("prompt {} + {n} tokens > context {}", ids.len(), m.ctx));
    }
    let mut sampler = Sampler::new(a.num("temp", "t", 0.0), a.num("top-p", "top-p", 0.9), a.num("seed", "s", 42));
    let (pf_wall, _) = m.prefill(&ids);
    let mut next = sampler.sample(m.logits.slice::<f32>());
    let (mut prev, mut pos) = (*ids.last().unwrap(), ids.len());
    let (mut walls, mut gpus) = (Vec::new(), Vec::new());
    let mut out = std::io::stdout();
    for _ in 0..n {
        if next == m.tok.eos {
            break;
        }
        out.write_all(&m.tok.decode(prev, next)).ok();
        out.flush().ok();
        m.set_token(pos, next);
        let (w, g) = m.step(pos);
        walls.push(w);
        gpus.push(g);
        prev = next;
        next = sampler.sample(m.logits.slice::<f32>());
        pos += 1;
    }
    println!();
    let (w, g) = (median(&walls), median(&gpus));
    let bpt = m.bytes_per_token() as f64;
    eprintln!(
        "\n-- prompt {} tok in {:.2}s ({:.1} tok/s) | generated {} tok: {:.1} ms/tok = {:.2} tok/s (GPU {:.1} ms) | weights read/tok {:.2} GB -> {:.1} GB/s ({:.0}% of M1 {M1_PEAK_GBS} GB/s)",
        ids.len(),
        pf_wall,
        ids.len() as f64 / pf_wall,
        walls.len(),
        w * 1e3,
        1.0 / w,
        g * 1e3,
        gb(bpt),
        gb(bpt) / w,
        100.0 * gb(bpt) / w / M1_PEAK_GBS
    );
    bench::record(
        "run",
        json!({"model": m.mf.path, "prompt_tokens": ids.len(), "prefill_tok_s": ids.len() as f64 / pf_wall,
               "gen_tokens": walls.len(), "decode_ms": w * 1e3, "decode_tok_s": 1.0 / w, "gpu_ms": g * 1e3,
               "gb_per_token": gb(bpt), "effective_gbs": gb(bpt) / w}),
    );
}

fn cmd_bench(a: &Args) {
    let m = Llama::load(&a.req("model", "m"), a.num("ctx", "c", 512));
    let g = &m.gpu;
    println!("\n== 1. memory bandwidth roofline (GPU reading a 1 GiB buffer)");
    let big = g.alloc(1 << 30);
    let sink = g.alloc(16);
    let mut best = 0f64;
    for _ in 0..5 {
        let mut c = g.cmd();
        ops::bw_read(g, &mut c, &big, &sink);
        best = best.max(gb(big.len as f64) / c.finish());
    }
    drop(big);
    println!("measured peak read bandwidth: {best:.1} GB/s  (M1 spec {M1_PEAK_GBS} GB/s)");

    println!("\n== 2. mat x vec kernels (one per distinct weight shape, 20 reps)");
    println!("{:<34}{:>8}{:>10}{:>10}{:>11}{:>9}", "weight", "format", "MB", "us", "GB/s", "% peak");
    let l0 = &m.layers[0];
    let cases: Vec<(&str, &Weight)> = vec![("q_proj (and k, v, o)", &l0.wq), ("gate_proj (and up)", &l0.gate), ("down_proj", &l0.down), ("lm_head", &m.head)];
    let mut krows = Vec::new();
    for (name, w) in cases {
        let (rows, cols) = w.shape();
        let (x, y) = (g.alloc(cols * 4), g.alloc(rows * 4));
        let reps = 20;
        let mut c = g.cmd();
        ops::matvec(g, &mut c, w, &x, &y, 0);
        c.finish(); // warm
        let mut c = g.cmd();
        for _ in 0..reps {
            ops::matvec(g, &mut c, w, &x, &y, 0);
        }
        let s = c.finish() / reps as f64;
        let gbs = gb(w.bytes() as f64) / s;
        println!("{name:<34}{:>8}{:>10.1}{:>10.1}{:>11.1}{:>8.0}%", w.kind(), w.bytes() as f64 / 1e6, s * 1e6, gbs, 100.0 * gbs / best);
        krows.push(json!({"weight": name, "format": w.kind(), "mb": w.bytes() as f64 / 1e6, "us": s * 1e6, "gbs": gbs}));
    }

    let n: usize = a.num("tokens", "n", 32);
    println!("\n== 3. end-to-end decode ({n} tokens after an 8-token prompt)");
    let prompt: Vec<u32> = vec![m.tok.bos, 450, 4996, 17354, 1701, 432, 17204, 975];
    m.prefill(&prompt);
    let (mut walls, mut gpus) = (Vec::new(), Vec::new());
    for i in 0..n {
        let pos = prompt.len() + i;
        m.set_token(pos, cllm::sampler::argmax(m.logits.slice::<f32>()));
        let (w, gs) = m.step(pos);
        walls.push(w);
        gpus.push(gs);
    }
    let (w, gs) = (median(&walls), median(&gpus));
    let bpt = m.bytes_per_token() as f64;
    println!("decode: {:.1} ms/token = {:.2} tok/s   (GPU {:.1} ms, CPU/launch overhead {:.1} ms)", w * 1e3, 1.0 / w, gs * 1e3, (w - gs) * 1e3);
    println!("weights read per token: {:.2} GB -> effective {:.1} GB/s = {:.0}% of measured peak", gb(bpt), gb(bpt) / w, 100.0 * gb(bpt) / w / best);
    println!("speed-of-light for this file at measured peak: {:.2} tok/s", best / gb(bpt));
    println!("\n== 4. memory");
    println!("model file {:.2} GB | KV cache {:.2} GB (ctx {}) | GPU: {}", gb(m.mf.file_bytes() as f64), gb(m.kv_bytes() as f64), m.ctx, g.info());
    bench::record(
        "bench",
        json!({"model": m.mf.path, "meta": m.mf.index.meta, "peak_gbs": best, "kernels": krows,
               "decode_ms": w * 1e3, "decode_tok_s": 1.0 / w, "gpu_ms": gs * 1e3, "gb_per_token": gb(bpt),
               "effective_gbs": gb(bpt) / w, "file_gb": gb(m.mf.file_bytes() as f64)}),
    );
}

fn read_tokens(a: &Args) -> Vec<u32> {
    if let Some(f) = a.get("tokens-file", "tokens-file") {
        let b = std::fs::read(f).unwrap_or_else(|e| die(&format!("{f}: {e}")));
        b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    } else {
        a.req("tokens", "tokens").split(',').map(|s| s.trim().parse().unwrap_or_else(|_| die("bad token id"))).collect()
    }
}

fn cmd_eval(a: &Args) {
    let ids = read_tokens(a);
    let m = Llama::load(&a.req("model", "m"), ids.len().max(16));
    let v = m.cfg.vocab;
    let chunk = 16;
    let lbuf = m.gpu.alloc(chunk * v * 4);
    for (i, &t) in ids.iter().enumerate() {
        m.set_token(i, t);
    }
    let t = Instant::now();
    let mut out: Vec<f32> = Vec::with_capacity(ids.len() * v);
    for start in (0..ids.len()).step_by(chunk) {
        let end = (start + chunk).min(ids.len());
        let mut c = m.gpu.cmd();
        for pos in start..end {
            m.encode(&mut c, pos, Some((&lbuf, (pos - start) * v)));
        }
        c.finish();
        out.extend_from_slice(&lbuf.slice::<f32>()[..(end - start) * v]);
    }
    let s = t.elapsed().as_secs_f64();
    let path = a.req("out", "o");
    let bytes: Vec<u8> = out.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(&path, bytes).unwrap_or_else(|e| die(&format!("{path}: {e}")));
    eprintln!("eval: {} tokens in {s:.2}s ({:.1} tok/s) -> {path}", ids.len(), ids.len() as f64 / s);
}

fn cmd_info(a: &Args) {
    let mf = ModelFile::open(&a.req("model", "m")).unwrap_or_else(|e| die(&e));
    let c = Cfg::from(&mf.index.config);
    println!("file      {} ({:.2} GB)", mf.path, gb(mf.file_bytes() as f64));
    println!("arch      LLaMA: {} layers, dim {}, heads {}, ffn {}, vocab {}", c.n_layers, c.dim, c.n_heads, c.ffn, c.vocab);
    println!("meta      {}", mf.index.meta);
    let mut kinds: HashMap<String, (usize, u64)> = HashMap::new();
    for e in mf.index.tensors.values() {
        let k = match &e.q {
            Some(q) => format!("q{} g{} {:?}", q.bits, q.group, q.codebook).to_lowercase(),
            None => e.dtype.clone(),
        };
        let ent = kinds.entry(k).or_default();
        ent.0 += 1;
        ent.1 += e.nbytes;
    }
    for (k, (n, b)) in kinds {
        println!("tensors   {n:>4} x {k:<16} {:.2} GB", gb(b as f64));
    }
    println!("gpu       {}", Gpu::new().info());
}

fn cmd_tokenize(a: &Args) {
    let mf = ModelFile::open(&a.req("model", "m")).unwrap_or_else(|e| die(&e));
    let tok = Tokenizer::from_json(&mf.index.tokenizer).unwrap_or_else(|e| die(&e));
    let ids = tok.encode(&a.req("prompt", "p"), !a.flag("no-bos"));
    println!("{}", serde_json::to_string(&ids).unwrap());
}

fn main() {
    let a = Args::parse();
    match a.cmd.as_str() {
        "run" => cmd_run(&a),
        "bench" => cmd_bench(&a),
        "eval" => cmd_eval(&a),
        "info" => cmd_info(&a),
        "tokenize" => cmd_tokenize(&a),
        _ => {
            eprintln!("usage: cllm-llama <run|bench|eval|info|tokenize> -m MODEL.cq [options]\n  see the header of models/llama/src/main.rs");
            std::process::exit(2)
        }
    }
}
