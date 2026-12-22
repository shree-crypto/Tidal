#!/bin/bash
P=$HOME/packs/olmoe; T=$HOME/data/wiki12k.txt
COMMON="--pack $P --text $T --ctx 512 --prefix 256 --max-tokens 4000 --cache-mb 300 --refine-top 2"
O=$HOME/res/xf-runs/q6.jsonl
run(){ tag=$1; shift; echo "{\"tag\":\"$tag\",\"res\":$("$@" 2>/dev/null | tail -1)}" >> $O; }
M=$HOME/target-main/release/tidal; B=$HOME/tidal-rate
run pr-rate3-b12 $B ppl $COMMON --budget-mb 12 --rate-reservoir 3
run pr-off-b12 $B ppl $COMMON --budget-mb 12
run main-top4-b55 $M ppl --pack $P --text $T --ctx 512 --prefix 256 --max-tokens 4000 --refine-top 4 --cache-mb 500 --budget-mb 56
run pr-rate3-b6 $B ppl $COMMON --budget-mb 6 --rate-reservoir 3
run main-b6 $M ppl $COMMON --budget-mb 6.6
echo QDONE >> $O
