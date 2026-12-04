//! cllm-convert: read tensors streamed by `tools/export_hf.py` on stdin, compress the 2-D weights
//! with our codebook format, and write a `.cq` file. Prints a compression report.
//!
//!   python tools/export_hf.py HF_DIR | cllm-convert --out work/model.cq --bits 4
//!
//! Stream framing: repeated [u32 LE header length][JSON header][payload]. Header kinds:
//! "meta" (config + tokenizer), "tensor" (name, dtype F16|BF16|F32, shape, nbytes), "end".

use cllm::bench;
use cllm::format::Writer;
use cllm::quant::{self, Codebook, QParams};
use half::{bf16, f16};
use serde_json::{json, Value};
use std::io::{BufReader, Read};
use std::time::Instant;

struct Opts {
    out: String,
    bits: u32,
    head_bits: u32,
    group: u32,
    codebook: Codebook,
    dense: bool,
}

fn usage() -> ! {
    eprintln!(
        "usage: <exporter> | cllm-convert --out FILE [--bits 4] [--head-bits 6] [--group 64] [--codebook km|nf|uniform] [--dense]\n\
         --bits       bits per weight index for transformer layers (2..8)\n\
         --head-bits  bits for the sensitive embedding / lm_head tables\n\
         --dense      store 2-D weights as plain fp16 (exact; used for verification)"
    );
    std::process::exit(2)
}

fn parse() -> Opts {
    let mut o = Opts { out: String::new(), bits: 4, head_bits: 6, group: 64, codebook: Codebook::Km, dense: false };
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
            "--dense" => {
                o.dense = true;
                i += 1;
                continue;
            }
            _ => usage(),
        }
        i += 2;
    }
    if o.out.is_empty() {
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

fn main() {
    let o = parse();
    let t0 = Instant::now();
    let mut inp = BufReader::with_capacity(1 << 24, std::io::stdin().lock());
    let mut w = Writer::create(&o.out).unwrap_or_else(|e| panic!("{}: {e}", o.out));
    let (mut config, mut tokenizer, mut source) = (Value::Null, Value::Null, Value::Null);
    // per-tensor report rows: (name, params, stored bits, sqnr dB or inf for exact)
    let mut rows: Vec<(String, usize, f64, f64)> = Vec::new();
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
                let t = Instant::now();
                let n: usize = shape.iter().product();
                if shape.len() == 1 {
                    w.add_f32(&name, shape, &x).unwrap();
                    rows.push((name, n, n as f64 * 32.0, f64::INFINITY));
                } else if o.dense {
                    let hx: Vec<f16> = x.iter().map(|&v| f16::from_f32(v)).collect();
                    w.add_f16(&name, shape, &hx).unwrap();
                    eprintln!("{name:<48} {n:>12} f16");
                    rows.push((name, n, n as f64 * 16.0, f64::INFINITY));
                } else {
                    let head = name.contains("embed_tokens") || name.contains("lm_head");
                    let bits = if head { o.head_bits } else { o.bits };
                    let (r, c) = (shape[0], shape[1..].iter().product());
                    let q = quant::quantize(&x, r, c, QParams { bits, group: o.group, codebook: o.codebook });
                    let (db, _) = quant::sqnr(&x, &q);
                    w.add_q(&name, &q, db).unwrap();
                    eprintln!(
                        "{name:<48} {r:>6}x{c:<6} q{bits} {:.3} b/w  SQNR {db:5.2} dB  {:.1}s",
                        q.bits_per_weight(),
                        t.elapsed().as_secs_f64()
                    );
                    rows.push((name, n, q.stored_bits() as f64, db));
                }
            }
            "end" => break,
            k => panic!("unknown stream record '{k}'"),
        }
    }
    if config.is_null() {
        panic!("no meta record received - is the exporter piped in?");
    }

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
    println!("time              {:.1} s", t0.elapsed().as_secs_f64());
    let mut rec = meta;
    rec["file"] = o.out.clone().into();
    rec["file_gb"] = (size as f64 / 1e9).into();
    bench::record("convert", rec);
}
