#!/bin/sh
# Convert a Hugging Face checkpoint into a .cq file.
#   tools/convert.sh HF_DIR OUT.cq [--layers N] [converter options: --bits 4 --head-bits 6 --group 64 --codebook km --dense]
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
HF="$1"; OUT="$2"; shift 2
LAYERS=""
if [ "$1" = "--layers" ]; then LAYERS="--layers $2"; shift 2; fi
"$ROOT/.venv/bin/python" "$ROOT/tools/export_hf.py" "$HF" $LAYERS | "$ROOT/target/release/cllm-convert" --out "$OUT" "$@"
