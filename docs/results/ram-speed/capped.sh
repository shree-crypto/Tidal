#!/bin/bash
# One alternating round in a 3.2 GB (3.2e9 bytes) cgroup v1 memory limit, file pages dropped first:
# capped.sh PACK TEXT OLD_TIDAL NEW_TIDAL LLAMA_BENCH GGUF
CG=$(awk -F: '$2=="memory"{print "/sys/fs/cgroup/memory" $3}' /proc/self/cgroup)/cap32
mkdir -p "$CG" && echo 3200000000 > "$CG/memory.limit_in_bytes" || exit 1
drop() { python3 -I -c 'import os,sys
for r,_,fs in os.walk(sys.argv[1]):
  for f in fs:
    d=os.open(os.path.join(r,f),os.O_RDONLY); os.posix_fadvise(d,0,0,os.POSIX_FADV_DONTNEED); os.close(d)' "$1"; }
capped() { echo 0 > "$CG/memory.max_usage_in_bytes"; sh -c 'echo $$ > "$0/cgroup.procs"; exec "$@"' "$CG" "$@"
  echo "peak_gb $(awk '{printf "%.2f", $1/1e9}' "$CG/memory.max_usage_in_bytes")"; }
OPT="--mode tidal --refine-top 4 --budget-mb 50 --cache-mb 500 --threads 4"
for b in "$3" "$4"; do
  drop "$1"; echo "tidal $b"
  capped "$b" run --pack "$1" --prompt "The history of the Roman Empire" --n 128 $OPT 2>&1 >/dev/null | grep -o "decode .*"
done
for b in "$3" "$4"; do
  drop "$1"; echo "tidal-ppl $b"
  capped "$b" ppl --pack "$1" --text "$2" --ctx 512 --prefix 256 --max-tokens 4096 $OPT 2>/dev/null
done
[ -n "$6" ] && drop "$(dirname "$6")" && echo "llama $6" &&
  capped "$5" -m "$6" -p 0 -n 128 -t 4 -r 1 --repack 0 -lm mmap -o jsonl 2>/dev/null | python3 -c 'import sys,json
l=sys.stdin.read().strip().splitlines(); print("tok_s", json.loads(l[-2])["avg_ts"], l[-1])'
exit 0
