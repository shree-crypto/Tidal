#!/bin/bash
while ! grep -q DONE grid3.log 2>/dev/null; do sleep 20; done
B=/home/user/target2/release/examples/channel_bundles
C="--pack /home/user/packs/olmoe --text /home/user/data/wt2_test.txt --ref-dir /home/user/lab/ref --trace /home/user/lab/trace_c200_r2.jsonl"
FAST="--dev-overhead-us 45 --dev-mbps 2500"
O="--order /home/user/lab/order.bin"
run() { echo "== $*" >> grid4.log; $B eval $C "$@" 2>>grid4.log | tee -a grid4.jsonl; }
# quality vs SSD bytes frontier at top-2 and top-4 (budget 50 MB/token ~ unconstrained on this disk)
run $FAST --refine-top 2 --budget-mb 50 --policy whole $O
run $FAST --refine-top 2 --budget-mb 50 --policy chunked $O
run $FAST --refine-top 2 --budget-mb 50 --policy bundles:4 $O
run $FAST --refine-top 2 --policy bundles:8 $O
run $FAST --refine-top 4 --policy whole $O
run $FAST --refine-top 4 --policy bundles:4 $O
run $FAST --refine-top 4 --budget-mb 50 --policy whole $O
run $FAST --refine-top 4 --budget-mb 50 --policy bundles:4 $O
echo DONE >> grid4.log
