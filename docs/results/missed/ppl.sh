#!/bin/bash
# Perplexity rows for the missed-papers techniques. OLMoE-1B-7B, --dense q4k --quant search pack,
# WikiText-2 test first 12,000 characters, ctx 512, 256 context tokens per window (1,280 scored).
set -u
P=/home/claude/models/olmoe.tidal
T=/home/claude/data/wiki12k.txt
O=/home/claude/runs/ppl.jsonl
C="--pack $P --text $T --ctx 512 --prefix 256 --max-tokens 4000"
row() { # label, binary, args...
  local label=$1 bin=/home/claude/bin/tidal-$2; shift 2
  local out
  out=$($bin ppl $C "$@" 2>/dev/null)
  echo "{\"row\":\"$label\",\"bin\":\"tidal-$(basename $bin | sed s/tidal-//)\",\"args\":\"$*\",\"result\":$out}" >> $O
  echo "$label $out" | cut -c1-400
}
T2="--refine-top 2 --cache-mb 300 --budget-mb 25"
T4="--refine-top 4 --cache-mb 500 --budget-mb 50"
S2="--refine-top 2 --cache-mb 100 --budget-mb 25"
row main-base main --mode base
row main-exact main --mode full --cache-mb 2000
for r in 1 2; do
row main-top2-r$r main $T2
row stale-top2-r$r least-stale $T2 --cache-policy stale
row main-top2-small-r$r main $S2
row stale-top2-small-r$r least-stale $S2 --cache-policy stale
done
row main-top4 main $T4
row stale-top4 least-stale $T4 --cache-policy stale
for b in 0.25 0.5 1.0; do row route-top2-b$b route-bias $T2 --route-bias $b; done
row route-top2-b0.5-r2 route-bias $T2 --route-bias 0.5
row route-top4-b0.5 route-bias $T4 --route-bias 0.5
row route-small-b0.5 route-bias $S2 --route-bias 0.5
for sh in 0.9 0.95 0.98; do row skip-top2-gain$sh expert-skip $T2 --skip-share $sh; done
row skip-top2-gate0.95 expert-skip $T2 --skip-share 0.95 --skip-score gate
row skip-top2-gain0.95-scale0.5 expert-skip $T2 --skip-share 0.95 --skip-scale 0.5
row skip-top2-gain0.9-scale0.5 expert-skip $T2 --skip-share 0.9 --skip-scale 0.5
echo DONE >> $O
