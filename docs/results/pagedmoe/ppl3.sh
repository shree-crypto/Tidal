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
R="--refine-rank profile --use-resident on"
row rep2-before-top2 $B X=1 $T2
row rep2-final-top2-profile-resident $A X=1 $T2 $R
row rep3-before-top2 $B X=1 $T2
row rep3-final-top2-profile-resident $A X=1 $T2 $R
row rep2-before-top4 $B X=1 $T4
row rep1-final-top4-profile-resident $A X=1 $T4 $R
row rep2-final-top4-profile-resident $A X=1 $T4 $R
echo DONE
