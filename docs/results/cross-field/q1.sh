#!/bin/bash
# queue 1: top-2, 300 MB cache, 25 MB/token; one run at a time
P=$HOME/packs/olmoe; T=$HOME/data/wiki12k.txt
COMMON="--pack $P --text $T --ctx 512 --prefix 256 --max-tokens 4000 --refine-top 2 --cache-mb 300 --budget-mb 25"
O=$HOME/res/xf-runs/q1.jsonl
run(){ tag=$1; bin=$2; shift 2; echo "{\"tag\":\"$tag\",\"res\":$($bin ppl $COMMON "$@" 2>/dev/null | tail -1)}" >> $O; }
M=$HOME/target-main/release/tidal; B=$HOME/tidal-xf
run main $M
run branch-off $B
run rate3 $B --rate-reservoir 3
run token $B --refine-rank token
run defer1 $B --defer-layers 1
run defer2 $B --defer-layers 2
echo QDONE >> $O
