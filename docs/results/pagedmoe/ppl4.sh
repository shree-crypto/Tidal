#!/bin/bash
# Perplexity rows for the PagedMoE comparison. Same VM, same pack, same text.
set -u
P=/home/claude/packs/olmoe-q4k-search
T=/home/claude/data/wiki12k.txt
O=/home/claude/tidal/docs/results/pagedmoe/ppl.jsonl
B=/home/claude/tidal-before
A=/home/claude/tidal-final
C="--pack $P --text $T --ctx 512 --prefix 256 --max-tokens 4000"
row() { # label, binary, env, args...
  local label=$1 bin=$2 envs=$3; shift 3
  local out
  out=$(env $envs $bin ppl $C "$@" 2>/dev/null)
  echo "{\"row\":\"$label\",\"bin\":\"$(basename $bin)\",\"env\":\"$envs\",\"args\":\"$*\",\"result\":$out}" >> $O
  echo "$label $out"
}
T2="--refine-top 2 --cache-mb 300 --budget-mb 25"
T4="--refine-top 4 --cache-mb 500 --budget-mb 50"
row final-top2-rep1 $A X=1 $T2
row final-top4-rep1 $A X=1 $T4
row final-top2-rep2 $A X=1 $T2
row final-top2-noresident $A X=1 $T2 --use-resident off
row final-top4-rep2 $A X=1 $T4
row final-top2-rep3 $A X=1 $T2
row final-top4-noresident $A X=1 $T4 --use-resident off
echo DONE
