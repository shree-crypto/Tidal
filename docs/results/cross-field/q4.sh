#!/bin/bash
# queue 4: repeats at 12 MB/token, token rank and entropy scaling on top of rate control, 4-agent bench
P=$HOME/packs/olmoe; T=$HOME/data/wiki12k.txt
COMMON="--pack $P --text $T --ctx 512 --prefix 256 --max-tokens 4000 --refine-top 2 --cache-mb 300"
O=$HOME/res/xf-runs/q4.jsonl
run(){ tag=$1; shift; echo "{\"tag\":\"$tag\",\"res\":$("$@" 2>/dev/null | tail -1)}" >> $O; }
M=$HOME/target-main/release/tidal; B=$HOME/tidal-xf2
run main-b12-r2 $M ppl $COMMON --budget-mb 12
run rate3-b12-r2 $B ppl $COMMON --budget-mb 12 --rate-reservoir 3
run rate3-b12-token $B ppl $COMMON --budget-mb 12 --rate-reservoir 3 --refine-rank token
run rate3-b12-ent1 $B ppl $COMMON --budget-mb 12 --rate-reservoir 3 --rate-entropy 1
run rate1-b12 $B ppl $COMMON --budget-mb 12 --rate-reservoir 1
run rate3-b25-r2 $B ppl $COMMON --budget-mb 25 --rate-reservoir 3
BC="--pack $P --agents 4 --tokens 64 --pause-every 16 --pause-len 8 --lending on --batch on --refine-top 2 --cache-mb 300 --budget-mb 12"
run bench-main $M bench $BC
run bench-rate3 $B bench $BC --rate-reservoir 3
echo QDONE >> $O
