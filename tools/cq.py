"""Independent NumPy reader/decoder for our .cq format.

Used to (a) check the file format from a second language and (b) feed our *decompressed*
weights into the Hugging Face reference, which separates engine error from compression error.
"""
import json

import numpy as np
import torch


class CQ:
    def __init__(self, path):
        self.path = path
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        if bytes(self.mm[:8]) != b"CLLMQ001":
            raise SystemExit(f"{path}: not a .cq file")
        off = int(np.frombuffer(self.mm[8:16].tobytes(), np.uint64)[0])
        n = int(np.frombuffer(self.mm[16:24].tobytes(), np.uint64)[0])
        self.index = json.loads(self.mm[off:off + n].tobytes())
        self.tensors = self.index["tensors"]

    def __contains__(self, k):
        return k in self.tensors

    def decode(self, name):
        e = self.tensors[name]
        b = self.mm[e["offset"]: e["offset"] + e["nbytes"]]
        shape = e["shape"]
        if e["dtype"] == "f32":
            return np.frombuffer(b, np.float32).reshape(shape).copy()
        if e["dtype"] == "f16":
            return np.frombuffer(b, np.float16).reshape(shape).astype(np.float32)
        q = e["q"]
        bits, group = q["bits"], q["group"]
        rows, cols = shape
        ng, wpg = cols // group, group * bits // 32
        levels = np.frombuffer(b[q["cb_off"]: q["cb_off"] + (2 ** bits) * 2], np.float16).astype(np.float32)
        scales = np.frombuffer(b[q["scales_off"]: q["scales_off"] + rows * ng * 2], np.float16).astype(np.float32).reshape(rows, ng)
        words = np.frombuffer(b[q["words_off"]: q["words_off"] + rows * ng * wpg * 4], np.uint32).reshape(rows, ng, wpg)
        out = np.empty((rows, cols), np.float32)
        shifts = np.arange(32, dtype=np.uint32)
        weights = (1 << np.arange(bits)).astype(np.uint32)
        for r0 in range(0, rows, 512):  # chunked to bound memory
            w = words[r0:r0 + 512]
            bitarr = ((w[..., None] >> shifts) & 1).astype(np.uint8)            # [r, ng, wpg, 32]
            codes = bitarr.reshape(len(w), ng, group, bits).astype(np.uint32) @ weights  # LSB-first stream
            out[r0:r0 + 512] = (scales[r0:r0 + 512, :, None] * levels[codes]).reshape(len(w), cols)
        n_out, n_runs = q.get("n_outliers", 0), q.get("n_runs", 0)
        if n_out:  # sparse exact corrections ("super weights")
            runs = np.frombuffer(b[q["runs_off"]: q["runs_off"] + n_runs * 12], np.uint32).reshape(n_runs, 3)
            ocols = np.frombuffer(b[q["ocols_off"]: q["ocols_off"] + n_out * 4], np.uint32)
            ovals = np.frombuffer(b[q["ovals_off"]: q["ovals_off"] + n_out * 4], np.float32)
            rows_of = np.repeat(runs[:, 0], runs[:, 2] - runs[:, 1])
            np.add.at(out, (rows_of, ocols), ovals)
        return out

    def __getitem__(self, name):
        return torch.from_numpy(self.decode(name))
