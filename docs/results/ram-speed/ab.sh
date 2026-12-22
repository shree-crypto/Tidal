#!/bin/bash
# ab.sh GGUF PACK rounds decode : alternate llama.cpp and Tidal
G=$1; P=$2; N=${3:-3}; D=${4:-64}; L=/home/claude/ggml-org/llama.cpp/build-zen4/bin; R=${R:-/home/claude/tidal/target/release/examples/rambench}
for i in $(seq $N); do
 $L/llama-bench -m $G -p 64 -n $D -r 3 -t 4 -o jsonl 2>/dev/null | python3 -c "
import sys,json
for l in sys.stdin:
  j=json.loads(l); print('llama', 'prompt' if j['n_prompt'] else 'decode', ' '.join('%.1f'%x for x in j['samples_ts']))"
 $L/llama-batched-bench -m $G -c 4096 -npp 64 -ntg $D -npl 4 -t 4 2>&1 | grep '^| ' | tail -1 | awk -F'|' '{print "llama x4 prompt",$7," decode",$9}'
 $R $P 4 64 $D 3 | sed 's/^/tidal /'
done
