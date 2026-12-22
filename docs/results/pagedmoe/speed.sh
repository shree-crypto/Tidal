#!/bin/bash
# Speed rows, before vs after, alternating, 3 rounds. Same VM, same pack.
set -u
P=/home/claude/packs/olmoe-q4k-search
O=/home/claude/tidal/docs/results/pagedmoe/speed.txt
B=/home/claude/tidal-before
A=/home/claude/tidal-final
PR="Explain how a hash map works, including collision handling, resizing and the expected time complexity of each operation."
cfgs=(
 "base|--mode base|--mode base"
 "full200|--mode full --cache-mb 200|--mode full --cache-mb 200"
 "top2|--refine-top 2 --cache-mb 300 --budget-mb 25|--refine-top 2 --cache-mb 300 --budget-mb 25"
 "top4|--refine-top 4 --cache-mb 500 --budget-mb 50|--refine-top 4 --cache-mb 500 --budget-mb 50"
)
for round in 1 2 3; do
  for c in "${cfgs[@]}"; do
    IFS='|' read -r name bargs aargs <<< "$c"
    for which in before after; do
      if [ $which = before ]; then bin=$B; args=$bargs; else bin=$A; args=$aargs; fi
      line=$($bin run --pack $P --prompt "$PR" --n 64 $args 2>&1 >/dev/null | grep '^prefill')
      echo "round=$round cfg=$name bin=$which args=[$args] :: $line" | tee -a $O
    done
  done
done
echo DONE
