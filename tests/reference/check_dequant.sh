#!/bin/bash
# Compare the Rust dequantizers with ggml's to_float on real tensors of the Qwen4 model.
# usage: check_dequant.sh <model part 1> <model part 2>   (needs target/release/engrammer-cli and the refdeq tool)
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
CLI=$ROOT/target/release/engrammer-cli
REF=${REFDEQ:-$ROOT/tests/reference/refdeq}
OUT=${OUT:-$ROOT/results/dequant}
mkdir -p "$OUT"
# name ggml_type_id values
while read -r name tid n; do
  "$CLI" dump "$1" "$2" --tensor "$name" --values "$n" --raw "$OUT/$name.raw" --f32 "$OUT/$name.rust.f32" >/dev/null
  "$REF" "$tid" "$OUT/$name.raw" "$n" "$OUT/$name.ref.f32"
  python3 -c "
import numpy as np,sys
a=np.fromfile('$OUT/$name.rust.f32',dtype=np.float32); b=np.fromfile('$OUT/$name.ref.f32',dtype=np.float32)
d=np.abs(a-b).max(); nz=np.count_nonzero(a)
print(f'{\"$name\":32s} n={a.size} max|rust-ref|={d:.3e} nonzero={nz} {\"PASS\" if d==0 else \"DIFF\"}')
"
done <<'LIST'
token_embd.weight 20 8192
output.weight 14 8192
blk.0.ffn_gate_exps.weight 12 8192
blk.40.attn_q.weight 13 8192
blk.0.attn_qkv_gate.weight 8 8192
blk.40.ffn_down_exps.weight 13 8192
LIST
