#!/bin/bash
# Channel-bundle grid: every line is one eval run; results append to grid.jsonl
B=/home/user/target/release/examples/channel_bundles
C="--pack /home/user/packs/olmoe --text /home/user/data/wt2_test.txt --ref-dir /home/user/lab/ref --trace /home/user/lab/trace_c200_r2.jsonl"
FAST="--dev-overhead-us 45 --dev-mbps 2500"
MID="--dev-overhead-us 100 --dev-mbps 1000"
SLOW="--dev-overhead-us 100 --dev-mbps 250 --budget-mb 12"
O="--order /home/user/lab/order.bin"
run() { echo "== $*" >> grid.log; $B eval $C "$@" 2>>grid.log | tee -a grid.jsonl; }
# A: fixed routing, top-1, this VM's disk
run $FAST --policy chunked $O --log logs/A_chunked.json
run $FAST --policy chunked
run $FAST --policy bundles:1 $O
run $FAST --policy bundles:2 $O
run $FAST --policy bundles:4 $O --log logs/A_b4.json
run $FAST --policy bundles:4
# B: 1 GB/s + 100 us (the report's assumption)
run $MID --policy whole $O
run $MID --policy chunked $O
run $MID --policy bundles:2 $O
run $MID --policy bundles:4 $O
# C: slow disk 250 MB/s
run $SLOW --policy whole $O
run $SLOW --policy chunked $O
run $SLOW --policy bundles:2 $O
run $SLOW --policy bundles:4 $O
# D: windows 10x shorter (GPU-speed compute), this disk
run $FAST --deadline-scale 0.1 --policy whole $O
run $FAST --deadline-scale 0.1 --policy chunked $O
run $FAST --deadline-scale 0.1 --policy bundles:4 $O
# E: top-2 candidates
run $FAST --refine-top 2 --policy whole $O
run $FAST --refine-top 2 --policy chunked $O
run $FAST --refine-top 2 --policy bundles:4 $O
# F: normal routing
run $FAST --routing normal --policy none
run $FAST --routing normal --policy whole $O --log logs/F_whole.json
run $FAST --routing normal --policy chunked $O
run $FAST --routing normal --policy bundles:4 $O
run $SLOW --routing normal --policy whole $O
run $SLOW --routing normal --policy chunked $O
run $SLOW --routing normal --policy bundles:4 $O
echo DONE >> grid.log
