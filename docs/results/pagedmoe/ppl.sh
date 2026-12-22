#!/bin/bash
# Perplexity rows for the PagedMoE comparison. Same VM, same pack, same text.
set -u
P=/home/claude/packs/olmoe-q4k-search
T=/home/claude/data/wiki12k.txt
O=/home/claude/tidal/docs/results/pagedmoe/ppl.jsonl
B=/home/claude/tidal-before
A=/home/claude/tidal-after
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
row before-base $B X=1 --mode base
row before-top2 $B X=1 $T2
row before-top4 $B X=1 $T4
row after-base-lut $A X=1 --mode base
row after-top2-gate-lut $A X=1 $T2 --refine-rank gate
row after-top2-profile-nolut $A TIDAL_NO_BASE_LUT=1 $T2 --refine-rank profile
row after-top2-profile-lut $A X=1 $T2 --refine-rank profile
row after-top2-profile-lut-resident $A X=1 $T2 --refine-rank profile --use-resident on
row after-top4-gate-lut $A X=1 $T4 --refine-rank gate
row after-top4-profile-nolut $A TIDAL_NO_BASE_LUT=1 $T4 --refine-rank profile
row after-top4-profile-lut $A X=1 $T4 --refine-rank profile
row after-top4-profile-lut-resident $A X=1 $T4 --refine-rank profile --use-resident on
row after-top2-gate-nolut $A TIDAL_NO_BASE_LUT=1 $T2 --refine-rank gate
row before-exact $B X=1 --mode full
echo DONE
