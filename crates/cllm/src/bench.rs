//! Measurement helpers and the results log (`results/history.jsonl`, one JSON object per run,
//! tagged with git revision + timestamp so progress can be tracked over time).

use serde_json::Value;
use std::io::Write;

/// Apple M1 unified-memory bandwidth (spec). Measured peak is reported by `bench`.
pub const M1_PEAK_GBS: f64 = 68.25;

/// Spec memory bandwidth (GB/s) of GPUs we have measured on, by Metal device name.
pub fn spec_peak_gbs(device: &str) -> Option<f64> {
    match device {
        "Apple M1" => Some(M1_PEAK_GBS),
        "AMD Radeon RX 5700 XT" => Some(448.0),
        _ => None,
    }
}

/// " (N% of <device> spec X GB/s)" if the device's spec is known, else "".
pub fn pct_of_spec(device: &str, gbs: f64) -> String {
    spec_peak_gbs(device).map(|p| format!(" ({:.0}% of {device} spec {p} GB/s)", 100.0 * gbs / p)).unwrap_or_default()
}

pub fn git_rev() -> String {
    std::process::Command::new("git")
        .args(["describe", "--always", "--dirty"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "nogit".into())
}

pub fn unix_time() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Append a record to results/history.jsonl (dir overridable with CLLM_RESULTS).
pub fn record(kind: &str, mut v: Value) {
    v["kind"] = kind.into();
    v["git"] = git_rev().into();
    v["time"] = unix_time().into();
    let dir = std::env::var("CLLM_RESULTS").unwrap_or_else(|_| "results".into());
    let _ = std::fs::create_dir_all(&dir);
    let path = format!("{dir}/history.jsonl");
    match std::fs::OpenOptions::new().create(true).append(true).open(&path) {
        Ok(mut f) => {
            let _ = writeln!(f, "{v}");
            eprintln!("[recorded -> {path}]");
        }
        Err(e) => eprintln!("could not write {path}: {e}"),
    }
}

pub fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[s.len() / 2]
}

pub fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

pub fn gb(bytes: f64) -> f64 {
    bytes / 1e9
}
