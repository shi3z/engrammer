#!/bin/bash
D=$(dirname "$0"); cd "$D"; export LD_LIBRARY_PATH=$D/llama.cpp/build/bin
M=models/qwen4_gguf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
for kind in last mid; do for L in 10 20 30 39; do for a in 0.5 1.0 2.0; do
  out=$(./hid_tool gen $M mh512 prompt_student_q.txt inj_${kind}_L${L}_a${a}.txt 12 2>/dev/null | head -1); printf "%s_L%s_a%s\t%s\n" $kind $L $a "$out"; done; done; done
echo LAST_TESTS_DONE
