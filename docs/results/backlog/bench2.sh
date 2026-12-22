#!/bin/bash
# After merging main: early KV restore blocking (#24, --kv-lead) vs background (--kv-async), and
# adaptive lending recheck. Raw lines -> res/bench2.jsonl
set -u
W=/mnt/project-files/backlog-work
P=/home/claude/packs/olmoe-q4k-search
O=$W/res/bench2.jsonl
B=/home/claude/tidal-merged
C="--pack $P --agents 4 --tokens 192 --force-text /home/claude/data/wiki_test_full.txt --refine-top 2 --budget-mb 25 --cache-mb 300 --ctx 4096 --pause-every 12"
row() { local label=$1; shift
  out=$(python3 $W/peakrss.py $B bench $C "$@")
  echo "{\"row\":\"$label\",\"args\":\"$*\",\"result\":$out}" >> $O; echo "$label done"; }
# round 1 of the simultaneous-return rows (F-*) ran before this edit; then staggered returns,
# where other agents decode while one agent's KV is read
for r in 1 2; do
row H-none --pause-len 12 --tool-tokens 64
row H-lead2-blocking --pause-len 12 --tool-tokens 64 --kv-lead 2
row H-lead2-async --pause-len 12 --tool-tokens 64 --kv-lead 2 --kv-async on
done
row G-fixed --pause-len 2
row G-adaptive --pause-len 2 --lend-min-pause 4
echo DONE
