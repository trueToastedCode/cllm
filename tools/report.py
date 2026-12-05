#!/usr/bin/env python3
"""Summarise results/history.jsonl: every convert / verify / bench / run so far, newest last."""
import json
import os
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "history.jsonl")
rows = [json.loads(l) for l in open(path) if l.strip()]


def ts(r):
    return datetime.fromtimestamp(r.get("time", 0)).strftime("%m-%d %H:%M")


def name(p):
    return os.path.basename(str(p or ""))


def gpu(r):
    # records from before the "gpu" field were all measured on the Apple M1
    g = r.get("gpu", "Apple M1")
    return g.replace("AMD Radeon ", "").replace("Apple ", "")


print("\n== compression (convert)")
print(f"{'when':<12}{'file':<28}{'b/w':>7}{'GB':>8}{'SQNR dB':>9}{'secs':>7}")
for r in rows:
    if r["kind"] == "convert":
        sq = r.get("mean_sqnr_db")
        print(f"{ts(r):<12}{name(r['file']):<28}{r['bits_per_weight']:>7.3f}{r['file_gb']:>8.2f}{(f'{sq:.2f}' if sq else 'exact'):>9}{r['convert_seconds']:>7.0f}")

print("\n== correctness / quality vs Hugging Face (verify)")
print(f"{'when':<12}{'model':<28}{'layers':>7}{'tok':>5}{'rel err':>10}{'top-1':>8}{'KL':>9}{'ppl ref':>11}{'ppl ours':>11}")
for r in rows:
    if r["kind"] == "verify":
        print(f"{ts(r):<12}{name(r['model']):<28}{str(r['layers'] or 'all'):>7}{r['tokens']:>5}{r['logit_rel_err']:>10.2e}{100 * r['top1']:>7.1f}%{r['kl']:>9.4f}{r['ppl_ref']:>11.3f}{r['ppl_ours']:>11.3f}")

print("\n== speed (bench / run)")
print(f"{'when':<12}{'kind':<7}{'gpu':<12}{'model':<28}{'tok/s':>7}{'ms/tok':>8}{'GB/tok':>8}{'GB/s':>7}{'git':>14}")
for r in rows:
    if r["kind"] in ("bench", "run"):
        print(f"{ts(r):<12}{r['kind']:<7}{gpu(r):<12}{name(r['model']):<28}{r['decode_tok_s']:>7.2f}{r['decode_ms']:>8.1f}{r['gb_per_token']:>8.2f}{r['effective_gbs']:>7.1f}{r.get('git', ''):>14}")
