#!/bin/bash
while ! grep -q QDONE $HOME/res/xf-runs/q2.jsonl 2>/dev/null; do sleep 10; done
P=$HOME/packs/olmoe; T=$HOME/data/wiki12k.txt
COMMON="--pack $P --text $T --ctx 512 --prefix 256 --max-tokens 4000 --refine-top 2 --cache-mb 300 --budget-mb 25"
O=$HOME/res/xf-runs/q3.jsonl
run(){ tag=$1; shift; echo "{\"tag\":\"$tag\",\"res\":$("$@" 2>/dev/null | tail -1)}" >> $O; }
D=$HOME/tidal-xf-diag; M=$HOME/target-main/release/tidal
run defer1-wait env TIDAL_DEFER_WAIT=1 $D ppl $COMMON --defer-layers 1
run token-r2 $D ppl $COMMON --refine-rank token
run main-r2 $M ppl $COMMON
run token-top4 $D ppl --pack $P --text $T --ctx 512 --prefix 256 --max-tokens 4000 --refine-top 4 --cache-mb 500 --budget-mb 50 --refine-rank token
run main-top4 $M ppl --pack $P --text $T --ctx 512 --prefix 256 --max-tokens 4000 --refine-top 4 --cache-mb 500 --budget-mb 50
echo QDONE >> $O
