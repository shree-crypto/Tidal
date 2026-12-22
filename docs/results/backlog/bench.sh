#!/bin/bash
# Backlog features on OLMoE-1B-7B (q4k dense, searched scales), 4 vCPU VM. Raw lines -> res/bench.jsonl
set -u
W=/mnt/project-files/backlog-work
P=/home/claude/packs/olmoe-q4k-search
O=$W/res/bench.jsonl
B=/home/claude/tidal-cosched
if [ ! -f $P/profile.bin ]; then
  $B pack --src /home/claude/models/olmoe --out $P --dense q4k --quant search > /home/claude/logs/pack.log 2>&1
  $B profile --pack $P >> /home/claude/logs/pack.log 2>&1
fi
C="--pack $P --agents 4 --tokens 192 --force-text /home/claude/data/wiki_test_full.txt --refine-top 2 --budget-mb 25 --cache-mb 300 --ctx 4096 --pause-every 12"
row() { local label=$1; shift
  out=$(python3 $W/peakrss.py $B bench $C "$@")
  echo "{\"row\":\"$label\",\"args\":\"$*\",\"result\":$out}" >> $O; echo "$label done"; }
for r in 1 2; do
row A-reserve --pause-len 12 --spill full --kv-account reserve
row A-used --pause-len 12 --spill full --kv-account used
done
row B-full --pause-len 12 --tool-tokens 64 --spill full
row B-incremental --pause-len 12 --tool-tokens 64 --spill incremental
for r in 1 2; do
row C-fixed --pause-len 12 --tool-tokens 64 --pause-sync on
row C-prefetch --pause-len 12 --tool-tokens 64 --pause-sync on --kv-prefetch on --restore-lead 2
row C-prefetch-g0 --pause-len 12 --tool-tokens 64 --pause-sync on --kv-prefetch on --restore-lead 2 --guard 0
done
for r in 1 2; do
row D-fixed --pause-len 2
row D-adaptive --pause-len 2 --lend-min-pause 4
row D-nolend --pause-len 2 --lending off
done
for r in 1 2; do
row E-restore-lead2 --pause-len 12 --tool-tokens 64 --pause-sync on --restore on --restore-lead 2
row E-restore-lead11 --pause-len 12 --tool-tokens 64 --pause-sync on --restore on --restore-lead 11
done
echo DONE
