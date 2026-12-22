#!/bin/bash
while ! grep -q QDONE $HOME/res/xf-runs/q4.jsonl 2>/dev/null; do sleep 10; done
P=$HOME/packs/olmoe; T=$HOME/data/wiki12k.txt
COMMON="--pack $P --text $T --ctx 512 --prefix 256 --max-tokens 4000 --refine-top 2 --cache-mb 300"
O=$HOME/res/xf-runs/q5.jsonl
run(){ tag=$1; shift; echo "{\"tag\":\"$tag\",\"res\":$("$@" 2>/dev/null | tail -1)}" >> $O; }
M=$HOME/target-main/release/tidal; B=$HOME/tidal-xf2
run main-b13 $M ppl $COMMON --budget-mb 13.2
run rate3-eta0-b12 $B ppl $COMMON --budget-mb 12 --rate-reservoir 3 --rate-eta 0
run rate8-b12 $B ppl $COMMON --budget-mb 12 --rate-reservoir 8
run rate3-top4 $B ppl --pack $P --text $T --ctx 512 --prefix 256 --max-tokens 4000 --refine-top 4 --cache-mb 500 --budget-mb 50 --rate-reservoir 3
echo QDONE >> $O
