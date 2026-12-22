#!/bin/bash
# queue 2: equal-SSD-bytes checks and ablations for rate control (top-2, 300 MB cache)
while ! grep -q QDONE $HOME/res/xf-runs/q1.jsonl; do sleep 10; done
P=$HOME/packs/olmoe; T=$HOME/data/wiki12k.txt
COMMON="--pack $P --text $T --ctx 512 --prefix 256 --max-tokens 4000 --refine-top 2 --cache-mb 300"
O=$HOME/res/xf-runs/q2.jsonl
run(){ tag=$1; bin=$2; shift 2; echo "{\"tag\":\"$tag\",\"res\":$($bin ppl $COMMON "$@" 2>/dev/null | tail -1)}" >> $O; }
M=$HOME/target-main/release/tidal; B=$HOME/tidal-xf
run main-b28 $M --budget-mb 28
run rate3-b22 $B --budget-mb 22.5 --rate-reservoir 3
run rateprice-b25 $B --budget-mb 25 --rate-reservoir 0.01
run rate3-eta1-b25 $B --budget-mb 25 --rate-reservoir 3 --rate-eta 1.0
run main-b12 $M --budget-mb 12
run rate3-b12 $B --budget-mb 12 --rate-reservoir 3
echo QDONE >> $O
