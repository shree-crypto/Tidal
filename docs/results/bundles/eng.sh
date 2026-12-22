#!/bin/bash
# real-engine A/B on OLMoE: plain pack vs channel-bundle pack (16 bundles, calibrated order)
T=/home/user/target3/release/tidal
P=/home/user/packs
X="--text /home/user/data/wt2_test.txt --max-tokens 2048"
run() { echo "== $*" >> eng.log; $T ppl "$@" $X 2>>eng.log | tee -a eng.jsonl; }
run --pack $P/olmoe --mode full --cache-mb 2000
run --pack $P/olmoe-b16 --mode full --cache-mb 2000
run --pack $P/olmoe --mode base
run --pack $P/olmoe-b16 --mode base
for R in 2 1; do
  run --pack $P/olmoe --refine-top $R --cache-mb 200
  run --pack $P/olmoe-b16 --refine-top $R --cache-mb 200
  run --pack $P/olmoe-b16 --refine-top $R --cache-mb 200 --bundles 4
  run --pack $P/olmoe-b16 --refine-top $R --cache-mb 200 --bundles 2
done
echo DONE >> eng.log
