//! cllm-qwen2: a program that runs exactly one architecture — Qwen2 / Qwen2.5 (Qwen2ForCausalLM).
//! Everything model-specific lives in this file; all building blocks come from the `cllm` framework.
//! Differences from LLaMA: grouped-query attention (n_kv < n_heads), biases on q/k/v, byte-level
//! BPE tokenizer, ChatML chat template, several stop tokens, logit rows beyond the tokenizer are padding.
//!
//! Commands:
//!   chat     -m FILE [--temp 0.7] [--top-p 0.8] [--top-k 20] [--n 1024] [--ctx 4096] [--system TEXT] [--quiet]
//!            interactive multi-turn chat (/reset, /stats, /quit); history stays in the KV cache
//!   check    -m FILE                         GPU kernels vs CPU decode on this file's tensors
//!   (all loading commands) [--host-layers N|auto]  discrete GPUs: keep the last N layers' weights
//!            in system RAM when the model + KV cache does not fit in VRAM (slower)
//!   info     -m FILE                         model + GPU summary, which --ctx fits in GPU memory
//!   run      -m FILE -p TEXT [-n 512] [--temp 0] [--raw] [--ctx 2048]   generate text + speed stats
//!   bench    -m FILE [--tokens 32]           bandwidth roofline, per-kernel GB/s, decode tok/s
//!   eval     -m FILE --tokens 1,2,3 | --tokens-file F  --out LOGITS [--batch 1] [--layers N]   logits for verification
//!   tokenize -m FILE | --hf HF_DIR  -p TEXT  token ids as JSON

use cllm::bench::{self, gb, median};
use cllm::format::ModelFile;
use cllm::gpu::{Buf, Caps, Cmd, Gpu};
use cllm::mem::MemPlan;
use cllm::ops::{self, Place, Weight, WeightLoader};
use cllm::sampler::Sampler;
use cllm::bpe::ByteBpe;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::Write;
use std::time::Instant;

// ------------------------------------------------------------------------------- the model

struct Cfg {
    dim: usize,
    n_layers: usize,
    n_heads: usize,
    /// key/value heads (grouped-query attention); kvd = n_kv * hd
    n_kv: usize,
    kvd: usize,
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
        let n_kv = v["num_key_value_heads"].as_u64().map(|x| x as usize).unwrap_or(n_heads);
        assert!(n_heads % n_kv == 0, "num_attention_heads must be a multiple of num_key_value_heads");
        assert!(!v["use_sliding_window"].as_bool().unwrap_or(false), "sliding-window attention is not implemented");
        let hd = dim / n_heads;
        Cfg {
            dim,
            n_layers: g("num_hidden_layers"),
            n_heads,
            n_kv,
            kvd: n_kv * hd,
            hd,
            ffn: g("intermediate_size"),
            vocab: g("vocab_size"),
            eps: v["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            theta: v["rope_theta"].as_f64().unwrap_or(1_000_000.0) as f32,
        }
    }
}

struct Layer {
    attn_norm: Weight,
    wq: Weight,
    wk: Weight,
    wv: Weight,
    bq: Weight,
    bk: Weight,
    bv: Weight,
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

struct Qwen2 {
    gpu: Gpu,
    cfg: Cfg,
    tok: ByteBpe,
    embed: Weight,
    layers: Vec<Layer>,
    norm: Weight,
    head: Weight,
    a: Acts,
    kc: Vec<Buf>,
    vc: Vec<Buf>,
    att_scratch: ops::AttnScratch,
    tokens: Buf,
    logits: Buf,
    ctx: usize,
    plan: MemPlan,
    mf: ModelFile, // last: weight buffers point into this mmap
}

/// `--host-layers`: transformer layers whose weights stay in system RAM (discrete GPUs only).
#[derive(Clone, Copy, PartialEq)]
enum HostLayers {
    /// none; fail with suggestions if the model does not fit
    Off,
    /// as few as needed to fit
    Auto,
    N(usize),
}

impl HostLayers {
    fn from_args(a: &Args) -> HostLayers {
        match a.get("host-layers", "host-layers").map(|s| s.as_str()) {
            None => HostLayers::Off,
            Some("auto") => HostLayers::Auto,
            Some(v) => HostLayers::N(v.parse().unwrap_or_else(|_| die("--host-layers takes a number or 'auto'"))),
        }
    }
}

/// Activation bytes (all batch buffers in `Acts`, plus split-attention scratch as an upper bound).
fn act_bytes(cfg: &Cfg) -> u64 {
    (BATCH * (5 * cfg.dim + 2 * cfg.kvd + 2 * cfg.ffn) * 4 + ops::AttnScratch::max_bytes(cfg.n_heads, cfg.hd, BATCH)) as u64
}

fn kv_bytes(cfg: &Cfg, ctx: usize) -> u64 {
    (2 * cfg.n_layers * ctx * cfg.kvd * 2) as u64
}

/// Padded bytes of the tensors of layer `i` and of everything outside the layers.
fn layer_bytes(mf: &ModelFile, cfg: &Cfg) -> (Vec<u64>, u64) {
    let mut per = vec![0u64; cfg.n_layers];
    let mut other = 0u64;
    for (name, e) in &mf.index.tensors {
        let layer = name.strip_prefix("model.layers.").and_then(|r| r.split('.').next()).and_then(|n| n.parse::<usize>().ok());
        match layer {
            Some(i) if i < cfg.n_layers => per[i] += e.padded,
            _ => other += e.padded,
        }
    }
    (per, other)
}

/// What goes where for `ctx` tokens with the last `host` layers in system RAM. The embedding
/// table is always read in place (one row per token), so it never takes VRAM.
fn plan_for(caps: &Caps, mf: &ModelFile, cfg: &Cfg, ctx: usize, host: usize, extra: &[(&str, u64)]) -> MemPlan {
    let (per, _) = layer_bytes(mf, cfg);
    let pad = |n: &str| mf.index.tensors.get(n).map(|e| e.padded).unwrap_or(0);
    let mut p = MemPlan::new(caps);
    let split = cfg.n_layers - host.min(cfg.n_layers);
    let dev_layers: u64 = per[..split].iter().sum();
    p.device("weights", dev_layers + pad("model.norm.weight") + pad("lm_head.weight"));
    p.device(&format!("KV cache (ctx {ctx})"), kv_bytes(cfg, ctx));
    p.device("activations", act_bytes(cfg));
    for (w, b) in extra {
        p.device(w, *b);
    }
    if caps.unified {
        p.device("embedding", pad("model.embed_tokens.weight"));
    } else {
        p.host("embedding", pad("model.embed_tokens.weight"));
        if host > 0 {
            p.host(&format!("{} layers", cfg.n_layers - split), per[split..].iter().sum());
        }
    }
    p
}

/// Decide the plan for this device or exit with a helpful message.
fn plan_or_die(gpu: &Gpu, mf: &ModelFile, cfg: &Cfg, ctx: usize, hl: HostLayers, extra: &[(&str, u64)]) -> (MemPlan, usize) {
    let caps = &gpu.caps;
    let mk = |host: usize| plan_for(caps, mf, cfg, ctx, host, extra);
    if caps.unified {
        let p = mk(0);
        if !p.fits() {
            eprintln!("warning: {} exceeds the GPU working-set budget; expect paging (try a smaller --ctx)", p.report());
        }
        return (p, 0);
    }
    let host = match hl {
        HostLayers::N(n) => n.min(cfg.n_layers),
        HostLayers::Auto => (0..=cfg.n_layers).find(|&h| mk(h).fits()).unwrap_or(cfg.n_layers),
        HostLayers::Off => 0,
    };
    let p = mk(host);
    if p.fits() {
        return (p, host);
    }
    // explain and suggest
    let mut msg = format!("model does not fit on {}:\n  {}\n", caps.name, p.report());
    let fixed = p.device_total() - kv_bytes(cfg, ctx);
    let per_tok = kv_bytes(cfg, 1);
    if p.available() > fixed + 256 * per_tok {
        let max_ctx = ((p.available() - fixed) / per_tok / 256 * 256) as usize;
        msg += &format!("  -> use --ctx {max_ctx} or less\n");
    }
    if let Some(h) = (host + 1..=cfg.n_layers).find(|&h| mk(h).fits()) {
        msg += &format!("  -> or keep {h} layers in system RAM (slower, read over PCIe every token): --host-layers {h} (or auto)\n");
    }
    die(msg.trim_end())
}


impl Qwen2 {
    /// Load with `-m`, `--ctx` (default `ctx`) and `--host-layers` from the command line.
    fn load_args(a: &Args, ctx: usize) -> Qwen2 {
        Self::load(&a.req("model", "m"), a.num("ctx", "c", ctx), HostLayers::from_args(a), &[])
    }

    /// `extra`: additional device allocations the command will make (for the memory plan).
    fn load(path: &str, ctx: usize, hl: HostLayers, extra: &[(&str, u64)]) -> Qwen2 {
        let t = Instant::now();
        let mf = ModelFile::open(path).unwrap_or_else(|e| die(&e));
        let gpu = Gpu::new();
        let cfg = Cfg::from(&mf.index.config);
        let tok = ByteBpe::from_json(&mf.index.tokenizer).unwrap_or_else(|e| die(&e));
        let ctx = ctx.min(ops::MAX_CTX);
        let (plan, host) = plan_or_die(&gpu, &mf, &cfg, ctx, hl, extra);
        let split = cfg.n_layers - host;
        let mut ld = WeightLoader::new(&gpu, &mf);
        let layers = (0..cfg.n_layers)
            .map(|i| {
                let place = if i < split { Place::Device } else { Place::Host };
                let mut p = |s: &str| ld.load(&format!("model.layers.{i}.{s}"), place);
                Layer {
                    attn_norm: p("input_layernorm.weight"),
                    wq: p("self_attn.q_proj.weight"),
                    wk: p("self_attn.k_proj.weight"),
                    wv: p("self_attn.v_proj.weight"),
                    bq: p("self_attn.q_proj.bias"),
                    bk: p("self_attn.k_proj.bias"),
                    bv: p("self_attn.v_proj.bias"),
                    wo: p("self_attn.o_proj.weight"),
                    ffn_norm: p("post_attention_layernorm.weight"),
                    gate: p("mlp.gate_proj.weight"),
                    up: p("mlp.up_proj.weight"),
                    down: p("mlp.down_proj.weight"),
                }
            })
            .collect();
        let embed = ld.load("model.embed_tokens.weight", Place::Host);
        let (norm, head) = (ld.load("model.norm.weight", Place::Device), ld.load("lm_head.weight", Place::Device));
        ld.finish();
        let f = |n: usize| gpu.alloc_dev(n * 4 * BATCH);
        let a = Acts { x: f(cfg.dim), xb: f(cfg.dim), q: f(cfg.dim), k: f(cfg.kvd), v: f(cfg.kvd), att: f(cfg.dim), ao: f(cfg.dim), hb: f(cfg.ffn), hb2: f(cfg.ffn) };
        let kc = (0..cfg.n_layers).map(|_| gpu.alloc_dev(ctx * cfg.kvd * 2)).collect();
        let vc = (0..cfg.n_layers).map(|_| gpu.alloc_dev(ctx * cfg.kvd * 2)).collect();
        let (tokens, logits) = (gpu.alloc(ctx * 4), gpu.alloc(cfg.vocab * 4));
        let att_scratch = ops::AttnScratch::new(&gpu, cfg.n_heads, cfg.hd, BATCH);
        eprintln!("loaded {path} in {:.2}s  ({} layers, dim {}, {}/{} heads, {})", t.elapsed().as_secs_f64(), cfg.n_layers, cfg.dim, cfg.n_heads, cfg.n_kv, gpu.info());
        eprintln!("memory: {}", plan.report());
        Qwen2 { gpu, cfg, tok, embed, layers, norm, head, a, kc, vc, att_scratch, tokens, logits, ctx, plan, mf }
    }

    /// Bytes of weights the GPU reads per generated token (the number that bounds speed).
    fn bytes_per_token(&self) -> usize {
        let l: usize = self
            .layers
            .iter()
            .map(|l| [&l.attn_norm, &l.wq, &l.wk, &l.wv, &l.bq, &l.bk, &l.bv, &l.wo, &l.ffn_norm, &l.gate, &l.up, &l.down].iter().map(|w| w.bytes()).sum::<usize>())
            .sum();
        l + self.norm.bytes() + self.head.bytes() + self.embed.bytes() / self.cfg.vocab
    }

    fn kv_bytes(&self) -> usize {
        kv_bytes(&self.cfg, self.ctx) as usize
    }

    fn set_token(&self, pos: usize, id: u32) {
        self.tokens.slice_mut::<u32>()[pos] = id;
    }

    /// Record the forward pass for tokens at positions pos0..pos0+n (ids already in `tokens`,
    /// n <= BATCH). Logits: none, last token only, or all n tokens (row-major) into a buffer.
    fn encode(&self, c: &mut Cmd, pos0: usize, n: usize, logits: Logits) {
        let (g, cf, a) = (&self.gpu, &self.cfg, &self.a);
        let (d, f) = (cf.dim, cf.ffn);
        assert!(n >= 1 && n <= BATCH && pos0 + n <= self.ctx, "positions {pos0}+{n} exceed context {}", self.ctx);
        ops::embed(g, c, &self.embed, &self.tokens, pos0, n, &a.x);
        for (l, ly) in self.layers.iter().enumerate() {
            // attention block
            ops::rmsnorm(g, c, &a.x, 0, &ly.attn_norm, &a.xb, 0, d, cf.eps, n);
            ops::matmul(g, c, &ly.wq, &a.xb, 0, &a.q, 0, n);
            ops::matmul(g, c, &ly.wk, &a.xb, 0, &a.k, 0, n);
            ops::matmul(g, c, &ly.wv, &a.xb, 0, &a.v, 0, n);
            ops::add_bias(g, c, &a.q, &ly.bq, d, n);
            ops::add_bias(g, c, &a.k, &ly.bk, cf.kvd, n);
            ops::add_bias(g, c, &a.v, &ly.bv, cf.kvd, n);
            ops::rope_cache(g, c, &a.q, &a.k, &a.v, &self.kc[l], &self.vc[l], pos0, n, cf.n_heads, cf.n_kv, cf.hd, cf.theta);
            ops::attention(g, c, &a.q, &self.kc[l], &self.vc[l], &a.att, pos0, n, cf.n_heads, cf.n_kv, cf.hd, &self.att_scratch);
            ops::matmul(g, c, &ly.wo, &a.att, 0, &a.ao, 0, n);
            ops::add(g, c, &a.x, &a.ao, n * d);
            // feed-forward block (SwiGLU)
            ops::rmsnorm(g, c, &a.x, 0, &ly.ffn_norm, &a.xb, 0, d, cf.eps, n);
            ops::matmul(g, c, &ly.gate, &a.xb, 0, &a.hb, 0, n);
            ops::matmul(g, c, &ly.up, &a.xb, 0, &a.hb2, 0, n);
            ops::silu_mul(g, c, &a.hb, &a.hb2, n * f);
            ops::matmul(g, c, &ly.down, &a.hb, 0, &a.ao, 0, n);
            ops::add(g, c, &a.x, &a.ao, n * d);
        }
        match logits {
            Logits::None => {}
            Logits::Last(buf) => {
                ops::rmsnorm(g, c, &a.x, (n - 1) * d, &self.norm, &a.xb, 0, d, cf.eps, 1);
                ops::matmul(g, c, &self.head, &a.xb, 0, buf, 0, 1);
            }
            Logits::All(buf, off) => {
                ops::rmsnorm(g, c, &a.x, 0, &self.norm, &a.xb, 0, d, cf.eps, n);
                ops::matmul(g, c, &self.head, &a.xb, 0, buf, off, n);
            }
        }
    }

    /// One decode step. Returns (wall seconds, GPU seconds).
    fn step(&self, pos: usize) -> (f64, f64) {
        let t = Instant::now();
        let mut c = self.gpu.cmd();
        self.encode(&mut c, pos, 1, Logits::Last(&self.logits));
        let gs = c.finish();
        (t.elapsed().as_secs_f64(), gs)
    }

    /// Process prompt tokens in batches of BATCH; logits of the last one.
    fn prefill(&self, ids: &[u32]) -> (f64, f64) {
        self.prefill_at(0, ids)
    }

    /// Append `ids` at positions start.. (earlier positions stay in the KV cache).
    fn prefill_at(&self, start: usize, ids: &[u32]) -> (f64, f64) {
        for (i, &t) in ids.iter().enumerate() {
            self.set_token(start + i, t);
        }
        let t = Instant::now();
        let mut c = self.gpu.cmd();
        for off in (0..ids.len()).step_by(BATCH) {
            let n = BATCH.min(ids.len() - off);
            let last = off + n == ids.len();
            self.encode(&mut c, start + off, n, if last { Logits::Last(&self.logits) } else { Logits::None });
        }
        let gs = c.finish();
        (t.elapsed().as_secs_f64(), gs)
    }
}

/// Max tokens per forward call (activation buffers are sized for this).
const BATCH: usize = 32;

enum Logits<'a> {
    None,
    Last(&'a Buf),
    All(&'a Buf, usize),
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

const QWEN_SYSTEM: &str = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

impl Qwen2 {
    /// Logits of real tokens only (rows beyond the tokenizer's ids are padding).
    fn real_logits(&self) -> &[f32] {
        &self.logits.slice::<f32>()[..self.tok.n_tokens().min(self.cfg.vocab)]
    }

    fn is_stop(&self, id: u32) -> bool {
        self.tok.eos.contains(&id)
    }

    /// <|im_end|>: closes a turn in the ChatML history.
    fn im_end(&self) -> u32 {
        self.tok.added_id("<|im_end|>").unwrap_or_else(|| die("tokenizer has no <|im_end|> token"))
    }
}

/// ChatML (Qwen2 chat template): system turn + one user turn, ready for the assistant's answer.
fn chatml(system: &str, user: &str) -> String {
    format!("<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
}

fn sampler_from(a: &Args, temp: f32, seed: u64) -> Sampler {
    // Qwen2.5-Instruct generation_config: temperature 0.7, top_p 0.8, top_k 20
    Sampler::new(a.num("temp", "t", temp), a.num("top-p", "top-p", 0.8), a.num("seed", "s", seed)).with_top_k(a.num("top-k", "top-k", 20))
}

fn cmd_run(a: &Args) {
    let m = Qwen2::load_args(a, 2048);
    let prompt = a.req("prompt", "p");
    let n: usize = a.num("n", "n", 512);
    let system = a.get("system", "system").cloned().unwrap_or_else(|| QWEN_SYSTEM.to_string());
    let text = if a.flag("raw") { prompt.clone() } else { chatml(&system, &prompt) };
    let ids = m.tok.encode(&text);
    if ids.is_empty() {
        die("empty prompt");
    }
    if ids.len() + n > m.ctx {
        die(&format!("prompt {} + {n} tokens > context {}", ids.len(), m.ctx));
    }
    let mut sampler = sampler_from(a, 0.0, 42);
    let (pf_wall, _) = m.prefill(&ids);
    let mut next = sampler.sample(m.real_logits());
    let mut pos = ids.len();
    let (mut walls, mut gpus) = (Vec::new(), Vec::new());
    let mut out = std::io::stdout();
    for _ in 0..n {
        if m.is_stop(next) {
            break;
        }
        out.write_all(&m.tok.token_bytes(next, false)).ok();
        out.flush().ok();
        m.set_token(pos, next);
        let (w, g) = m.step(pos);
        walls.push(w);
        gpus.push(g);
        next = sampler.sample(m.real_logits());
        pos += 1;
    }
    println!();
    let (w, g) = (median(&walls), median(&gpus));
    let bpt = m.bytes_per_token() as f64;
    eprintln!(
        "\n-- prompt {} tok in {:.2}s ({:.1} tok/s) | generated {} tok: {:.1} ms/tok = {:.2} tok/s (GPU {:.1} ms) | weights read/tok {:.2} GB -> {:.1} GB/s{}",
        ids.len(),
        pf_wall,
        ids.len() as f64 / pf_wall,
        walls.len(),
        w * 1e3,
        1.0 / w,
        g * 1e3,
        gb(bpt),
        gb(bpt) / w,
        bench::pct_of_spec(&m.gpu.caps.name, gb(bpt) / w)
    );
    bench::record(
        "run",
        json!({"model": m.mf.path, "gpu": m.gpu.caps.name, "prompt_tokens": ids.len(), "prefill_tok_s": ids.len() as f64 / pf_wall,
               "gen_tokens": walls.len(), "decode_ms": w * 1e3, "decode_tok_s": 1.0 / w, "gpu_ms": g * 1e3,
               "gb_per_token": gb(bpt), "effective_gbs": gb(bpt) / w}),
    );
}

/// Interactive multi-turn chat (ChatML). The conversation lives in the KV cache: each turn only
/// prefills the new user message, then streams the answer until a stop token. Every answer is
/// closed with <|im_end|> in the cache, and the next turn starts with "\n<|im_start|>user\n",
/// exactly as the chat template renders a conversation.
fn cmd_chat(a: &Args) {
    let m = Qwen2::load_args(a, 4096);
    let max_new: usize = a.num("n", "n", 1024);
    let mut sampler = sampler_from(a, 0.7, cllm::bench::unix_time());
    let system = a.get("system", "system").cloned().unwrap_or_else(|| QWEN_SYSTEM.to_string());
    let quiet = a.flag("quiet");
    let im_end = m.im_end();
    eprintln!("\nchat ready ({} tokens of context). Commands: /reset  /stats  /quit   (Ctrl-D exits)\n", m.ctx);
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    let mut pos = 0usize; // tokens currently in the KV cache
    let mut turns = 0usize;
    let mut last_stats = String::new();
    loop {
        print!("\x1b[1myou>\x1b[0m ");
        out.flush().ok();
        let mut line = String::new();
        if stdin.read_line(&mut line).unwrap_or(0) == 0 {
            println!();
            break;
        }
        let msg = line.trim();
        match msg {
            "" => continue,
            "/quit" | "/exit" => break,
            "/reset" => {
                (pos, turns) = (0, 0);
                println!("(conversation cleared)");
                continue;
            }
            "/stats" => {
                println!("{} turns, {pos}/{} context tokens used. last turn: {last_stats}", turns, m.ctx);
                continue;
            }
            _ => {}
        }
        let text = if pos == 0 { chatml(&system, msg) } else { format!("\n<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n") };
        let ids = m.tok.encode(&text);
        if pos + ids.len() + 16 > m.ctx {
            println!("(context full: {pos}/{} tokens — type /reset to start a new conversation)", m.ctx);
            continue;
        }
        let (pf, _) = m.prefill_at(pos, &ids);
        pos += ids.len();
        print!("\x1b[1;36mai>\x1b[0m ");
        let t = Instant::now();
        let mut n_gen = 0;
        loop {
            let next = sampler.sample(m.real_logits());
            let stop = m.is_stop(next) || n_gen >= max_new || pos + 1 >= m.ctx;
            // the answer (and its <|im_end|>) becomes part of the history for the next turn
            m.set_token(pos, if stop { im_end } else { next });
            m.step(pos);
            pos += 1;
            if stop {
                break;
            }
            out.write_all(&m.tok.token_bytes(next, false)).ok();
            out.flush().ok();
            n_gen += 1;
        }
        turns += 1;
        let s = t.elapsed().as_secs_f64();
        last_stats = format!("prompt {} tok in {:.2}s, answer {n_gen} tok at {:.1} tok/s", ids.len(), pf, n_gen as f64 / s.max(1e-9));
        println!();
        if !quiet {
            println!("\x1b[2m[{last_stats} | context {pos}/{}]\x1b[0m", m.ctx);
        }
    }
}

fn cmd_bench(a: &Args) {
    let m = Qwen2::load_args(a, 512);
    let g = &m.gpu;
    // bandwidth probe: 1 GiB, or what is left of the device budget (>= 64 MiB)
    let left = m.plan.available().saturating_sub(m.plan.device_total());
    let probe = (left.min(1 << 30) as usize / (16 << 20) * (16 << 20)).max(64 << 20);
    println!("\n== 1. memory bandwidth roofline (GPU reading a {:.2} GB buffer)", probe as f64 / 1e9);
    let big = g.alloc_dev(probe);
    let sink = g.alloc(16);
    let mut best = 0f64;
    for _ in 0..5 {
        let mut c = g.cmd();
        ops::bw_read(g, &mut c, &big, &sink);
        best = best.max(gb(big.len as f64) / c.finish());
    }
    drop(big);
    println!("measured peak read bandwidth: {best:.1} GB/s{}", bench::pct_of_spec(&g.caps.name, best));

    println!("\n== 2. mat x vec kernels (one per distinct weight shape, 20 reps)");
    println!("{:<34}{:>8}{:>10}{:>10}{:>11}{:>9}", "weight", "format", "MB", "us", "GB/s", "% peak");
    let l0 = &m.layers[0];
    let cases: Vec<(&str, &Weight)> = vec![("q_proj (and o)", &l0.wq), ("k_proj (and v)", &l0.wk), ("gate_proj (and up)", &l0.gate), ("down_proj", &l0.down), ("lm_head", &m.head)];
    let mut krows = Vec::new();
    for (name, w) in cases {
        let (rows, cols) = w.shape();
        let (x, y) = (g.alloc_dev(cols * 4), g.alloc_dev(rows * 4));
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

    println!("\n== 2b. prefill mat x mat ({BATCH} tokens per weight read, 10 reps)");
    println!("{:<34}{:>8}{:>10}{:>10}", "weight", "format", "ms", "GFLOP/s");
    let mut mrows = Vec::new();
    let l0 = &m.layers[0];
    for (name, w) in [("q_proj (and o)", &l0.wq), ("k_proj (and v)", &l0.wk), ("gate_proj (and up)", &l0.gate), ("down_proj", &l0.down)] {
        let (rows, cols) = w.shape();
        let (x, y) = (g.alloc_dev(BATCH * cols * 4), g.alloc_dev(BATCH * rows * 4));
        let mut c = g.cmd();
        ops::matmul(g, &mut c, w, &x, 0, &y, 0, BATCH);
        c.finish();
        let reps = 10;
        let mut c = g.cmd();
        for _ in 0..reps {
            ops::matmul(g, &mut c, w, &x, 0, &y, 0, BATCH);
        }
        let s = c.finish() / reps as f64;
        let gflops = 2.0 * (rows * cols * BATCH) as f64 / s / 1e9;
        println!("{name:<34}{:>8}{:>10.2}{:>10.0}", w.kind(), s * 1e3, gflops);
        mrows.push(json!({"weight": name, "format": w.kind(), "ms": s * 1e3, "gflops": gflops}));
    }

    let n: usize = a.num("tokens", "n", 32);
    println!("\n== 3. end-to-end decode ({n} tokens after an 8-token prompt)");
    let prompt: Vec<u32> = m.tok.encode("The quick brown fox jumps over the lazy dog");
    m.prefill(&prompt);
    let (mut walls, mut gpus) = (Vec::new(), Vec::new());
    for i in 0..n {
        let pos = prompt.len() + i;
        m.set_token(pos, cllm::sampler::argmax(m.real_logits()));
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
        json!({"model": m.mf.path, "gpu": g.caps.name, "meta": m.mf.index.meta, "peak_gbs": best, "kernels": krows, "prefill_kernels": mrows,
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
    let mut m = Qwen2::load(&a.req("model", "m"), ids.len().max(16), HostLayers::from_args(a), &[]);
    // --layers N: run only the first N transformer layers (then norm + lm_head), for verification
    if let Some(n) = a.get("layers", "layers") {
        let n: usize = n.parse().unwrap_or_else(|_| die("bad --layers"));
        m.layers.truncate(n);
        m.cfg.n_layers = m.layers.len();
    }
    let v = m.cfg.vocab;
    // --batch 1 forces the token-by-token (decode) path; default uses batched prefill kernels
    let chunk: usize = a.num("batch", "batch", BATCH).clamp(1, BATCH);
    let lbuf = m.gpu.alloc(chunk * v * 4);
    for (i, &t) in ids.iter().enumerate() {
        m.set_token(i, t);
    }
    let t = Instant::now();
    let mut out: Vec<f32> = Vec::with_capacity(ids.len() * v);
    for start in (0..ids.len()).step_by(chunk) {
        let n = chunk.min(ids.len() - start);
        let mut c = m.gpu.cmd();
        m.encode(&mut c, start, n, Logits::All(&lbuf, 0));
        c.finish();
        out.extend_from_slice(&lbuf.slice::<f32>()[..n * v]);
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
    println!("arch      Qwen2: {} layers, dim {}, heads {} (kv {}), ffn {}, vocab {}", c.n_layers, c.dim, c.n_heads, c.n_kv, c.ffn, c.vocab);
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
    let gpu = Gpu::new();
    println!("gpu       {}", gpu.info());
    for ctx in [512, 1024, 2048, 4096] {
        let p = plan_for(&gpu.caps, &mf, &c, ctx, 0, &[]);
        let verdict = if p.fits() {
            "fits".to_string()
        } else if gpu.caps.unified {
            "over budget (paging)".to_string()
        } else {
            match (1..=c.n_layers).find(|&h| plan_for(&gpu.caps, &mf, &c, ctx, h, &[]).fits()) {
                Some(h) => format!("needs --host-layers {h}"),
                None => "does not fit".to_string(),
            }
        };
        println!("ctx {ctx:<5} {:.2} GB of {:.2} GB usable: {verdict}", p.device_total() as f64 / 1e9, p.available() as f64 / 1e9);
    }
}

/// GPU kernels vs CPU decode on the REAL tensors of this file (first and last rows of each
/// weight kind, decode path and batched prefill path).
fn cmd_check(a: &Args) {
    let m = Qwen2::load(&a.req("model", "m"), 64, HostLayers::from_args(a), &[]);
    let g = &m.gpu;
    let names = ["model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight", "model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.down_proj.weight", "lm_head.weight"];
    let ws = [&m.layers[0].wq, &m.layers[0].wk, &m.layers[0].gate, &m.layers[0].down, &m.head];
    let mut ok = true;
    for (name, w) in names.iter().zip(ws) {
        let (rows, cols) = w.shape();
        let n_tok = 5;
        let x: Vec<f32> = (0..n_tok * cols).map(|i| (i * 7919 % 1000) as f32 / 500.0 - 1.0).collect();
        let (xb, y) = (g.upload(&x), g.alloc(n_tok * rows * 4));
        for (nt, label) in [(1usize, "decode"), (n_tok, "batched")] {
            let mut c = g.cmd();
            ops::matmul(g, &mut c, w, &xb, 0, &y, 0, nt);
            c.finish();
            let mut worst = 0f64;
            for (r0, r1) in [(0usize, 64usize), (rows - 64, rows)] {
                let dq = m.mf.decode_rows(name, r0, r1);
                for t in 0..nt {
                    let want = cllm::cpu::matvec(&dq, r1 - r0, cols, &x[t * cols..(t + 1) * cols]);
                    worst = worst.max(cllm::cpu::rel_err(&y.slice::<f32>()[t * rows + r0..t * rows + r1], &want));
                }
            }
            let pass = worst < 1e-4;
            ok &= pass;
            println!("{:<44} {:>6} {:<8} rel err {worst:.2e}  {}", name, w.kind(), label, if pass { "ok" } else { "FAIL" });
        }
    }
    println!("{}", if ok { "check: all kernels match the CPU decode of this file" } else { "check: MISMATCH" });
    if !ok {
        std::process::exit(1);
    }
}

/// Token ids of -p TEXT, from a .cq file (-m) or straight from a Hugging Face directory (--hf).
fn cmd_tokenize(a: &Args) {
    let rec = match a.get("hf", "hf") {
        Some(d) => cllm::bpe::record_from_hf(std::path::Path::new(d)).unwrap_or_else(|e| die(&e)),
        None => ModelFile::open(&a.req("model", "m")).unwrap_or_else(|e| die(&e)).index.tokenizer,
    };
    let tok = ByteBpe::from_json(&rec).unwrap_or_else(|e| die(&e));
    let text = match a.get("prompt-file", "prompt-file") {
        Some(f) => std::fs::read_to_string(f).unwrap_or_else(|e| die(&format!("{f}: {e}"))),
        None => a.req("prompt", "p"),
    };
    println!("{}", serde_json::to_string(&tok.encode(&text)).unwrap());
}

fn main() {
    let a = Args::parse();
    match a.cmd.as_str() {
        "run" => cmd_run(&a),
        "chat" => cmd_chat(&a),
        "bench" => cmd_bench(&a),
        "eval" => cmd_eval(&a),
        "info" => cmd_info(&a),
        "tokenize" => cmd_tokenize(&a),
        "check" => cmd_check(&a),
        _ => {
            eprintln!("usage: cllm-qwen2 <chat|run|bench|eval|check|info|tokenize> -m MODEL.cq [options]\n  see the header of models/qwen2/src/main.rs");
            std::process::exit(2)
        }
    }
}
