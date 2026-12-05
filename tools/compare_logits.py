#!/usr/bin/env python3
"""Compare two logits files written by `cllm-llama eval` (float32, row-major [tokens, vocab]).

    python3 tools/compare_logits.py A.f32 B.f32 [--vocab 32000]

Reports, per token position: relative L2 error ||A-B|| / ||B||, max |A-B| / max|B|,
top-1 agreement and KL(softmax B || softmax A). B is the reference. Pure Python (no numpy),
so it runs anywhere; ~2 s for 128 x 32000.
"""
import argparse
import math
from array import array


def load(path):
    a = array("f")
    with open(path, "rb") as f:
        a.frombytes(f.read())
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b", help="reference")
    ap.add_argument("--vocab", type=int, default=32000)
    x = ap.parse_args()
    A, B, V = load(x.a), load(x.b), x.vocab
    assert len(A) == len(B) and len(A) % V == 0, f"sizes differ or not a multiple of vocab: {len(A)} vs {len(B)}"
    T = len(A) // V
    rel, mx, kl, top = [], [], [], 0
    for t in range(T):
        a, b = A[t * V:(t + 1) * V], B[t * V:(t + 1) * V]
        d2 = sum((p - q) * (p - q) for p, q in zip(a, b))
        n2 = sum(q * q for q in b)
        rel.append(math.sqrt(d2 / n2))
        mx.append(max(abs(p - q) for p, q in zip(a, b)) / max(abs(q) for q in b))
        ia, ib = max(range(V), key=a.__getitem__), max(range(V), key=b.__getitem__)
        top += ia == ib
        ma, mb = a[ia], b[ib]
        za = math.log(sum(math.exp(p - ma) for p in a)) + ma
        zb = math.log(sum(math.exp(q - mb) for q in b)) + mb
        kl.append(sum(math.exp(q - zb) * ((q - zb) - (p - za)) for p, q in zip(a, b)))
    print(f"{T} positions x {V}")
    print(f"relative L2 error   mean {sum(rel) / T:.2e}   max {max(rel):.2e}")
    print(f"max-abs / max|ref|  mean {sum(mx) / T:.2e}   max {max(mx):.2e}")
    print(f"top-1 agreement     {top}/{T}")
    print(f"KL(ref || a)        mean {sum(kl) / T:.2e}   max {max(kl):.2e}")


if __name__ == "__main__":
    main()
