#!/bin/bash
while ! grep -q DONE grid2.log 2>/dev/null; do sleep 20; done
B=/home/user/target2/release/examples/channel_bundles
C="--pack /home/user/packs/olmoe --text /home/user/data/wt2_test.txt --ref-dir /home/user/lab/ref --trace /home/user/lab/trace_c200_r2.jsonl"
FAST="--dev-overhead-us 45 --dev-mbps 2500"
SLOW="--dev-overhead-us 100 --dev-mbps 250 --budget-mb 12"
OG="--order /home/user/lab/order_group.bin"
run() { echo "== $*" >> grid3.log; $B eval $C "$@" 2>>grid3.log | tee -a grid3.jsonl; }
run $FAST --policy bundles:4 $OG
run $FAST --refine-top 2 --policy bundles:4 $OG
run $SLOW --policy bundles:4 $OG
echo DONE >> grid3.log
