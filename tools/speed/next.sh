# SPDX-License-Identifier: AGPL-3.0-only
# Which rows the rented test machine times when it picks up a new commit of this branch; its run.sh
# sources this file, with RND = the round's number. tidal-gpu has both cache changes on;
# tidal-evict is the same build with a prompt allowed to push writing experts out of the cache,
# tidal-halves with an expert's two halves cached apart, tidal-neither with both.
E="TIDAL_PROMPT_EVICTS=1" H="TIDAL_ONE_CACHE=0"
P="TIDAL_GPU_PROMPT_ROWS=1000000000" # round 13: moving a prompt's busiest experts read long prompts slower (37 against 53 tok/s at 16 GB), so off in every row
sw_() { case $1 in tidal-evict) echo "env $P $E ";; tidal-halves) echo "env $P $H ";; tidal-neither) echo "env $P $E $H ";; *) echo "env $P ";; esac; }
echo "== round $RND: $(git -C src/tidal log -1 --format=%h), evict = $E, halves = $H" >> $R/live.txt
TEX="{75/68}" # rounds 12 and 13's best settings
three_ $R/ram.jsonl 48 8 "--base ssd --cache-mb 3000" tidal-gpu tidal-evict tidal-halves
three_ $R/ram.jsonl 48 16 "--base ssd --cache-mb 6200" tidal-gpu tidal-evict tidal-halves
three_ $R/ram.jsonl 48 8 "--base ssd --cache-mb 4000" tidal-c4000 # one cache may like a larger share
RND=${RND}2 # again in the other order: does the result repeat?
three_ $R/ram.jsonl 48 8 "--base ssd --cache-mb 3000" tidal-neither tidal-gpu
three_ $R/ram.jsonl 48 16 "--base ssd --cache-mb 6200" tidal-neither tidal-gpu
