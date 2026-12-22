#!/bin/bash
# usage: cg_llama.sh QUANT; llama-bench decode speed in the 3.2 GB memory cgroup after evicting the GGUF's pages
set -e
CG=/sys/fs/cgroup/memory/process_api/01a29dc6-8b66-70dd-8d4f-901aa89f3588/claude-code-bash/cap32
python3 -I /home/claude/benchscripts/evict.py /home/claude/gguf
sh -c "echo \$\$ > $CG/cgroup.procs; exec /home/claude/llama.cpp/build/bin/llama-bench -m /home/claude/gguf/olmoe-$1.gguf -p 0 -n 64 -t 4 -r 1 --repack 0 -lm mmap -o jsonl" 2>/dev/null | python3 -c "import sys,json;d=json.loads(sys.stdin.read().strip().splitlines()[-1]);print(\"llama-$1\", round(d[\"avg_ts\"],2))"
