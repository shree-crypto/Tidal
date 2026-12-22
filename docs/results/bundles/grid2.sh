#!/bin/bash
# runs after grid.sh: equal-bytes comparison, replay checks, I/O-timing jitter, free generation
while ! grep -q DONE grid.log; do sleep 20; done
B=/home/user/target2/release/examples/channel_bundles
C="--pack /home/user/packs/olmoe --text /home/user/data/wt2_test.txt --ref-dir /home/user/lab/ref --trace /home/user/lab/trace_c200_r2.jsonl"
FAST="--dev-overhead-us 45 --dev-mbps 2500"
O="--order /home/user/lab/order.bin"
run() { echo "== $*" >> grid2.log; $B eval $C "$@" 2>>grid2.log | tee -a grid2.jsonl; }
# equal bytes: whole under the byte budgets that bundles:1/2/4 used
run $FAST --policy whole $O --budget-mb 2.2
run $FAST --policy whole $O --budget-mb 4.2
run $FAST --policy whole $O --budget-mb 7.8
# replay determinism
run $FAST --policy chunked $O --replay logs/A_chunked.json
run $FAST --routing normal --policy whole $O --replay logs/F_whole.json --steps-out logs/F_whole_replay_steps.json
run $FAST --routing normal --policy whole $O --steps-out logs/F_whole_steps.json
# I/O timing jitter (lognormal sigma 0.4 on every read), normal routing
for P in whole chunked bundles:4; do
  T=${P/:/}
  [ $P != whole ] && run $FAST --routing normal --policy $P $O --log logs/J0_$T.json --steps-out logs/J0_${T}_steps.json
  for S in 1 2; do
    run $FAST --routing normal --policy $P $O --jitter 0.4 --seed $S --log logs/J${S}_$T.json --steps-out logs/J${S}_${T}_steps.json
  done
done
# free-running greedy generation, 64 tokens from 8 prompts
for P in whole chunked bundles:4; do
  T=${P/:/}
  for J in "0 1" "0.4 1" "0.4 2"; do set -- $J
    run $FAST --routing normal --policy $P $O --gen 64 --jitter $1 --seed $2 --gen-out logs/G_${T}_j$1_s$2.json
  done
done
echo DONE >> grid2.log
