cd /home/claude
for i in 1 2 3; do for m in models/tiny-q4_k_m.gguf gg/olmoe-q4_k_m.gguf; do for b in build-native; do L=ggml-org/llama.cpp/$b/bin
echo "$b $m"; $L/llama-bench -m $m -p 64 -n 64 -r 2 -t 4 -o jsonl 2>/dev/null | python3 -c "
import sys,json
for l in sys.stdin:
  j=json.loads(l); print('prompt' if j['n_prompt'] else 'decode', ' '.join('%.1f'%x for x in j['samples_ts']))"
$L/llama-batched-bench -m $m -c 4096 -npp 64 -ntg 64 -npl 4 -t 4 2>&1 | grep '^| ' | tail -1 | awk -F'|' '{print "x4 prompt",$7," decode",$9}'
done; done; done > res/amx.txt
