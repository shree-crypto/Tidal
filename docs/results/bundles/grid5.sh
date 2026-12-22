#!/bin/bash
# I/O-timing variance where deadlines bind: 250 MB/s disk, normal routing
while ! grep -q DONE grid4.log 2>/dev/null; do sleep 20; done
B=/home/user/target2/release/examples/channel_bundles
C="--pack /home/user/packs/olmoe --text /home/user/data/wt2_test.txt --ref-dir /home/user/lab/ref --trace /home/user/lab/trace_c200_r2.jsonl"
SLOW="--dev-overhead-us 100 --dev-mbps 250 --budget-mb 12 --routing normal"
O="--order /home/user/lab/order.bin"
run() { echo "== $*" >> grid5.log; $B eval $C "$@" 2>>grid5.log | tee -a grid5.jsonl; }
for P in whole bundles:4; do
  T=${P/:/}
  for J in "0 1" "0.4 1" "0.4 2"; do set -- $J
    run $SLOW --policy $P $O --jitter $1 --seed $2 --log logs/S_${T}_j$1_s$2.json --steps-out logs/S_${T}_j$1_s$2_steps.json
    run $SLOW --policy $P $O --jitter $1 --seed $2 --gen 64 --gen-out logs/SG_${T}_j$1_s$2.json
  done
done
echo DONE >> grid5.log
