//! cllm-convert: compress a checkpoint's 2-D weights with our codebook format and write a `.cq`
//! file. Prints a compression report. Two input modes:
//!
//!   python tools/export_hf.py HF_DIR | cllm-convert --out work/model.cq --bits 4   (stream)
//!   cllm-convert --hf HF_DIR --out work/model.cq --bits 4                          (native)
//!
//! Stream mode (LLaMA 1/2, sentencepiece, activation-aware via --act in the exporter): repeated
//! [u32 LE header length][JSON header][payload]; header kinds "meta" (config + tokenizer),
//! "tensor" (name, dtype F16|BF16|F32, shape, nbytes), "end".
//!
//! Native mode (no Python; byte-level BPE models such as Qwen2): reads config.json,
//! tokenizer.json, generation_config.json and the *.safetensors shards directly. With
//! `--fetch URL` missing shards are downloaded (curl) one at a time just before they are
//! converted and deleted right after, so the peak disk use is one shard plus the output.

use cllm::bench;
use cllm::format::Writer;
use cllm::quant::{self, Codebook, QParams};
use half::{bf16, f16};
use memmap2::Mmap;
use serde_json::{json, Value};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;

struct Opts {
    out: String,
    bits: u32,
    head_bits: u32,
    group: u32,
    codebook: Codebook,
    dense: bool,
    outlier_sigma: f32,
    col_ratio: f32,
    max_cols: usize,
    hf: Option<String>,
    fetch: Option<String>,
    keep_shards: bool,
    layers: Option<usize>,
}

fn usage() -> ! {
    eprintln!(
        "usage: <exporter> | cllm-convert --out FILE [options]\n\
         \x20      cllm-convert --hf HF_DIR --out FILE [--fetch BASE_URL] [--keep-shards] [--layers N] [options]\n\
         --bits       bits per weight index for transformer layers (2..8)\n\
         --head-bits  bits for the sensitive embedding / lm_head tables\n\
         --group      weights per scale group (32|64|128)\n\
         --dense      store 2-D weights as plain fp16 (exact; used for verification)\n\
         --outlier-sigma S  store weights with |w| > S x RMS exactly as sparse exceptions (default 12, 0 = off)\n\
         native mode (--hf): read config.json, tokenizer.json and *.safetensors directly (no Python)\n\
         --fetch URL  download missing shards from URL/<shard> (e.g. https://huggingface.co/ORG/MODEL/resolve/main)\n\
         \x20            one at a time, and delete each downloaded shard once it is converted\n\
         --keep-shards  do not delete downloaded shards\n\
         --layers N   keep only the first N transformer layers\n\
         activation-aware mode (stream mode, exporter given --act FILE from tools/calibrate.py):\n\
         --col-ratio R      input columns with activation RMS > R x median are stored exactly (default 16)\n\
         --max-cols N       at most N such columns per tensor (default 8)"
    );
    std::process::exit(2)
}

fn parse() -> Opts {
    let mut o = Opts {
        out: String::new(),
        bits: 4,
        head_bits: 6,
        group: 64,
        codebook: Codebook::Km,
        dense: false,
        outlier_sigma: 12.0,
        col_ratio: 16.0,
        max_cols: 8,
        hf: None,
        fetch: None,
        keep_shards: false,
        layers: None,
    };
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < a.len() {
        let v = || a.get(i + 1).cloned().unwrap_or_else(|| usage());
        match a[i].as_str() {
            "--out" => o.out = v(),
            "--bits" => o.bits = v().parse().unwrap_or_else(|_| usage()),
            "--head-bits" => o.head_bits = v().parse().unwrap_or_else(|_| usage()),
            "--group" => o.group = v().parse().unwrap_or_else(|_| usage()),
            "--codebook" => o.codebook = v().parse().unwrap_or_else(|e| panic!("{e}")),
            "--outlier-sigma" => o.outlier_sigma = v().parse().unwrap_or_else(|_| usage()),
            "--col-ratio" => o.col_ratio = v().parse().unwrap_or_else(|_| usage()),
            "--max-cols" => o.max_cols = v().parse().unwrap_or_else(|_| usage()),
            "--hf" => o.hf = Some(v()),
            "--fetch" => o.fetch = Some(v().trim_end_matches('/').to_string()),
            "--layers" => o.layers = Some(v().parse().unwrap_or_else(|_| usage())),
            "--dense" | "--keep-shards" => {
                if a[i] == "--dense" {
                    o.dense = true
                } else {
                    o.keep_shards = true
                }
                i += 1;
                continue;
            }
            _ => usage(),
        }
        i += 2;
    }
    if o.out.is_empty() || (o.fetch.is_some() && o.hf.is_none()) {
        usage()
    }
    o
}

fn to_f32(dtype: &str, b: &[u8]) -> Vec<f32> {
    match dtype {
        "F16" => b.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        "BF16" => b.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        "F32" => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        d => panic!("unsupported dtype {d}"),
    }
}

/// Compresses tensors into the writer and keeps the numbers for the report.
struct Conv<'a> {
    o: &'a Opts,
    w: Writer,
    /// per-tensor report rows: (name, params, stored bits, sqnr dB or inf for exact)
    rows: Vec<(String, usize, f64, f64)>,
    n_outliers: usize,
    n_prot_cols: usize,
    act_db: Vec<(f64, f64)>,
}

impl Conv<'_> {
    fn tensor(&mut self, name: &str, shape: Vec<usize>, x: &[f32], act: Option<&[f32]>) {
        let o = self.o;
        let t = Instant::now();
        let n: usize = shape.iter().product();
        let name = name.to_string();
        if shape.len() == 1 {
            self.w.add_f32(&name, shape, x).unwrap();
            self.rows.push((name, n, n as f64 * 32.0, f64::INFINITY));
        } else if o.dense {
            let hx: Vec<f16> = x.iter().map(|&v| f16::from_f32(v)).collect();
            self.w.add_f16(&name, shape, &hx).unwrap();
            eprintln!("{name:<48} {n:>12} f16");
            self.rows.push((name, n, n as f64 * 16.0, f64::INFINITY));
        } else {
            let head = name.contains("embed_tokens") || name.contains("lm_head");
            let bits = if head { o.head_bits } else { o.bits };
            let (r, c) = (shape[0], shape[1..].iter().product());
            // the embedding is a row lookup (no matmul), so it gets no sparse exceptions
            let sigma = if name.contains("embed_tokens") { 0.0 } else { o.outlier_sigma };
            let aw = quant::Aware { sigma, max_frac: 1e-3, act, col_ratio: o.col_ratio, max_cols: o.max_cols };
            let (q, n_cols) = quant::quantize_aware(x, r, c, QParams { bits, group: o.group, codebook: o.codebook }, &aw);
            let (db, _) = quant::sqnr(x, &q);
            let adb = act.map(|a| quant::sqnr_act(x, &q, a));
            self.w.add_q(&name, &q, db).unwrap();
            self.n_outliers += q.outliers.len();
            self.n_prot_cols += n_cols;
            if let Some(v) = adb {
                self.act_db.push((v, n as f64));
            }
            eprintln!(
                "{name:<48} {r:>6}x{c:<6} q{bits} {:.3} b/w  SQNR {db:5.2} dB{}  exceptions {:>6} ({n_cols} cols)  {:.1}s",
                q.bits_per_weight(),
                adb.map(|v| format!(" (act-weighted {v:5.2})")).unwrap_or_default(),
                q.outliers.len(),
                t.elapsed().as_secs_f64()
            );
            self.rows.push((name, n, q.stored_bits() as f64, db));
        }
    }
}

/// Stream mode: records from tools/export_hf.py on stdin. Returns (config, tokenizer, source).
fn read_stream(cv: &mut Conv) -> (Value, Value, Value) {
    let mut inp = BufReader::with_capacity(1 << 24, std::io::stdin().lock());
    let (mut config, mut tokenizer, mut source) = (Value::Null, Value::Null, Value::Null);
    loop {
        let mut lb = [0u8; 4];
        if inp.read_exact(&mut lb).is_err() {
            break;
        }
        let mut hb = vec![0u8; u32::from_le_bytes(lb) as usize];
        inp.read_exact(&mut hb).expect("header");
        let h: Value = serde_json::from_slice(&hb).expect("header json");
        match h["kind"].as_str().unwrap_or("") {
            "meta" => {
                config = h["config"].clone();
                tokenizer = h["tokenizer"].clone();
                source = h["source"].clone();
            }
            "tensor" => {
                let name = h["name"].as_str().unwrap().to_string();
                let shape: Vec<usize> = serde_json::from_value(h["shape"].clone()).unwrap();
                let mut data = vec![0u8; h["nbytes"].as_u64().unwrap() as usize];
                inp.read_exact(&mut data).expect("payload");
                let x = to_f32(h["dtype"].as_str().unwrap(), &data);
                drop(data);
                // optional calibration stats: RMS of the activations entering each input column
                let act: Option<Vec<f32>> = h["act_nbytes"].as_u64().map(|n| {
                    let mut b = vec![0u8; n as usize];
                    inp.read_exact(&mut b).expect("act payload");
                    to_f32("F32", &b)
                });
                cv.tensor(&name, shape, &x, act.as_deref());
            }
            "end" => break,
            k => panic!("unknown stream record '{k}'"),
        }
    }
    if config.is_null() {
        panic!("no meta record received - is the exporter piped in?");
    }
    (config, tokenizer, source)
}

fn read_json(p: &Path) -> Value {
    let s = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    serde_json::from_slice(&s).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// Shard file names in order (model.safetensors.index.json, else model.safetensors).
fn shard_names(dir: &Path) -> Vec<String> {
    let ix = dir.join("model.safetensors.index.json");
    if ix.exists() {
        let mut v: Vec<String> = read_json(&ix)["weight_map"].as_object().unwrap().values().map(|x| x.as_str().unwrap().to_string()).collect();
        v.sort();
        v.dedup();
        v
    } else {
        vec!["model.safetensors".into()]
    }
}

fn fetch(url: &str, dst: &Path) {
    let part = dst.with_extension("part");
    eprintln!("[fetch] {url}");
    let ok = std::process::Command::new("curl")
        // --retry-all-errors: also retry refused / failed connections (e.g. network briefly down)
        .args(["-fL", "--retry", "30", "--retry-delay", "10", "--retry-all-errors", "-C", "-", "-#", "-o"])
        .arg(&part)
        .arg(url)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ok {
        eprintln!("error: download failed: {url} (rerun to resume)");
        std::process::exit(1);
    }
    std::fs::rename(&part, dst).expect("rename downloaded shard");
}

/// Native mode: config + tokenizer + safetensors shards from a directory.
fn read_hf(cv: &mut Conv, o: &Opts) -> (Value, Value, Value) {
    let dir = PathBuf::from(o.hf.as_ref().unwrap());
    let mut config = read_json(&dir.join("config.json"));
    let n_layers_all = config["num_hidden_layers"].as_u64().expect("config.num_hidden_layers") as usize;
    let n_layers = o.layers.map(|l| l.min(n_layers_all)).unwrap_or(n_layers_all);
    config["num_hidden_layers"] = n_layers.into();
    let tied = config["tie_word_embeddings"].as_bool().unwrap_or(false);
    let tokenizer = cllm::bpe::record_from_hf(&dir).unwrap_or_else(|e| panic!("{e}"));
    let keep = |name: &str| -> bool {
        if let Some(rest) = name.strip_prefix("model.layers.") {
            let l: usize = rest.split('.').next().unwrap().parse().unwrap();
            return l < n_layers;
        }
        name.starts_with("model.") || name == "lm_head.weight"
    };
    let shards = shard_names(&dir);
    let (mut seen, mut have_head) = (0usize, false);
    for (si, sh) in shards.iter().enumerate() {
        let path = dir.join(sh);
        let fetched = !path.exists();
        if fetched {
            match &o.fetch {
                Some(base) => fetch(&format!("{base}/{sh}"), &path),
                None => panic!("{} missing (use --fetch URL to download shards)", path.display()),
            }
        }
        let f = std::fs::File::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let mm = unsafe { Mmap::map(&f) }.expect("mmap shard");
        let hlen = u64::from_le_bytes(mm[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&mm[8..8 + hlen]).expect("safetensors header");
        let data = &mm[8 + hlen..];
        let mut ts: Vec<(String, Value)> = header.as_object().unwrap().iter().filter(|(k, _)| *k != "__metadata__").map(|(k, v)| (k.clone(), v.clone())).collect();
        ts.sort_by_key(|(_, v)| v["data_offsets"][0].as_u64().unwrap());
        eprintln!("[shard {}/{}] {sh}: {} tensors", si + 1, shards.len(), ts.len());
        for (name, v) in ts {
            if !keep(&name) {
                continue;
            }
            let (s, e) = (v["data_offsets"][0].as_u64().unwrap() as usize, v["data_offsets"][1].as_u64().unwrap() as usize);
            let shape: Vec<usize> = serde_json::from_value(v["shape"].clone()).unwrap();
            let x = to_f32(v["dtype"].as_str().unwrap(), &data[s..e]);
            cv.tensor(&name, shape.clone(), &x, None);
            seen += 1;
            have_head |= name == "lm_head.weight";
            if tied && name == "model.embed_tokens.weight" {
                cv.tensor("lm_head.weight", shape, &x, None); // tied embeddings: same matrix
                have_head = true;
            }
        }
        drop(mm);
        if fetched && !o.keep_shards {
            std::fs::remove_file(&path).unwrap_or_else(|e| panic!("delete {}: {e}", path.display()));
            eprintln!("[shard {}/{}] converted; deleted the downloaded {sh}", si + 1, shards.len());
        }
    }
    assert!(have_head, "no lm_head.weight (and tie_word_embeddings is false)");
    eprintln!("{seen} tensors from {} shard(s)", shards.len());
    (config, tokenizer, dir.display().to_string().into())
}

fn main() {
    let o = parse();
    let t0 = Instant::now();
    let w = Writer::create(&o.out).unwrap_or_else(|e| panic!("{}: {e}", o.out));
    let mut cv = Conv { o: &o, w, rows: Vec::new(), n_outliers: 0, n_prot_cols: 0, act_db: Vec::new() };
    let (config, tokenizer, source) = if o.hf.is_some() { read_hf(&mut cv, &o) } else { read_stream(&mut cv) };
    let Conv { w, rows, n_outliers, n_prot_cols, act_db, .. } = cv;

    // ---- report
    let all_params: usize = rows.iter().map(|r| r.1).sum();
    let all_bits: f64 = rows.iter().map(|r| r.2).sum();
    let q: Vec<_> = rows.iter().filter(|r| r.3.is_finite()).collect();
    let wsum: f64 = q.iter().map(|r| r.1 as f64).sum();
    let mean_db = q.iter().map(|r| r.3 * r.1 as f64).sum::<f64>() / wsum.max(1.0);
    let worst = q.iter().min_by(|a, b| a.3.partial_cmp(&b.3).unwrap());
    let meta = json!({
        "source": source,
        "dense": o.dense,
        "bits": o.bits, "head_bits": o.head_bits, "group": o.group, "codebook": o.codebook,
        "outlier_sigma": o.outlier_sigma, "outliers": n_outliers,
        "act_aware": !act_db.is_empty(), "protected_cols": n_prot_cols,
        "mean_act_sqnr_db": if act_db.is_empty() { Value::Null } else {
            (act_db.iter().map(|(d, n)| d * n).sum::<f64>() / act_db.iter().map(|(_, n)| n).sum::<f64>()).into() },
        "params": all_params,
        "bits_per_weight": all_bits / all_params.max(1) as f64,
        "mean_sqnr_db": if q.is_empty() { Value::Null } else { mean_db.into() },
        "convert_seconds": t0.elapsed().as_secs_f64(),
    });
    let size = w.finish(config, tokenizer, meta.clone()).unwrap();
    let fp16 = all_params as f64 * 2.0;
    println!("\n== compression report: {}", o.out);
    println!("parameters        {:.3} B", all_params as f64 / 1e9);
    println!("file size         {:.2} GB  (fp16: {:.2} GB -> {:.2}x smaller)", size as f64 / 1e9, fp16 / 1e9, fp16 / size as f64);
    println!("bits / weight     {:.3}  (all tensors; scales + codebooks included)", all_bits / all_params as f64);
    if let Some(wr) = worst {
        println!("weight SQNR       {mean_db:.2} dB mean (param-weighted); worst: {} {:.2} dB", wr.0, wr.3);
    }
    println!("exact exceptions  {n_outliers} weights (|w| > {} x RMS + {n_prot_cols} massive-activation columns)", o.outlier_sigma);
    if !act_db.is_empty() {
        println!("activation-aware  yes; mean act-weighted SQNR {:.2} dB", meta["mean_act_sqnr_db"].as_f64().unwrap_or(0.0));
    }
    println!("time              {:.1} s", t0.elapsed().as_secs_f64());
    let mut rec = meta;
    rec["file"] = o.out.clone().into();
    rec["file_gb"] = (size as f64 / 1e9).into();
    bench::record("convert", rec);
}
