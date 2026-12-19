#!/bin/bash
D=$(dirname "$0"); cd "$D"; export LD_LIBRARY_PATH=$D/llama.cpp/build/bin
M=models/qwen4_gguf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
run(){ name=$1; inj=$2; out=$(./hid_tool gen $M mh512 prompt_student_q.txt $inj 12 2>/dev/null | head -1); printf "%s\t%s\n" "$name" "$out"; }
run "none" inject_none.txt
for L in 10 20 30 39; do for a in 0.5 1.0 2.0; do run "France_pos17_L${L}_a${a}" inj_pos17_L${L}_a${a}.txt; done; done
run "control_CompanyX_pos2_L39_a1.0" inj_ctrl_company_L39_a1.0.txt
run "Paris_pos10_L39_a1.0" inj_paris_L39_a1.0.txt
run "Paris+France_L39_a1.0" inj_paris_france_L39_a1.0.txt
run "chain3_L39_a1.0" inj_chain3_L39_a1.0.txt
echo POS_TESTS_DONE
