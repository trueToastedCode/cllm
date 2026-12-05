#!/bin/sh
# Convert a Hugging Face checkpoint into a .cq file.
#   tools/convert.sh HF_DIR OUT.cq [--layers N] [--act STATS.npz] [converter options]
# converter options: --bits 4 --head-bits 6 --group 64 --codebook km --dense --outlier-sigma 12 ...
# --act: activation statistics from tools/calibrate.py -> activation-aware compression
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
HF="$1"; OUT="$2"; shift 2
EXP=""
while [ "$1" = "--layers" ] || [ "$1" = "--act" ]; do EXP="$EXP $1 $2"; shift 2; done
"$ROOT/.venv/bin/python" "$ROOT/tools/export_hf.py" "$HF" $EXP | "$ROOT/target/release/cllm-convert" --out "$OUT" "$@"
