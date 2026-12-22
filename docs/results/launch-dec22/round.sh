#!/bin/bash
# One alternating round in the 3.2 GB cgroup. Output lines: label value...
CG=/sys/fs/cgroup/memory/process_api/01a29dc6-8b66-70dd-8d4f-901aa89f3588/claude-code-bash/cap32
T=/home/claude/tidal/target/release/tidal; P=/home/claude/packs/olmoe.tidal; L=/home/claude/llama.cpp/build/bin/llama-bench
TOPT="--mode tidal --refine-top 4 --budget-mb 50 --cache-mb 500 --threads 4"
capped() { echo 0 > $CG/memory.max_usage_in_bytes; sh -c "echo \$\$ > $CG/cgroup.procs; exec $*"; echo "  peak_gb $(awk '{printf "%.2f", $1/1e9}' $CG/memory.max_usage_in_bytes)" >&2; }
python3 -I /home/claude/benchscripts/evict.py $P
capped $T ppl --pack $P --text /home/claude/bench/wt_small.txt --ctx 512 --prefix 256 --max-tokens 4096 $TOPT 2>>/home/claude/bench/round.err | python3 -c "import sys,json;d=json.loads(sys.stdin.read());print('tidal-ppl-run ppl',round(d['ppl'],3),'decode_tok_s',round(d['decode_tok_s'],2),'scored',d['tokens_scored'],'ssd_mb_tok',round(d['decode_ssd_mb_per_token'],1))"
python3 -I /home/claude/benchscripts/evict.py $P
capped $T run --pack $P --prompt \"The history of the Roman Empire\" --n 256 $TOPT 2>&1 >/dev/null | grep -o "decode .*" | sed 's/^/tidal-run-256 /'
for q in q4_k_m q2_k; do
  python3 -I /home/claude/benchscripts/evict.py /home/claude/gguf
  capped $L -m /home/claude/gguf/olmoe-$q.gguf -p 0 -n 256 -t 4 -r 1 --repack 0 -lm mmap -o jsonl 2>/dev/null | python3 -c "import sys,json;d=json.loads(sys.stdin.read().strip().splitlines()[-1]);print('llama-$q-256 tok_s', round(d['avg_ts'],2))"
done
