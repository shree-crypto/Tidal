# SPDX-License-Identifier: AGPL-3.0-only
# Which rows the rented test machine times when it picks up a new commit of this branch; its run.sh
# sources this file, with RND = the round's number. "tidal-off" is the same build with the new change
# switched off: with each speed change, put its switch below.
OFF="TIDAL_GPU_PROMPT_ROWS=1000000000" # the busiest-experts prompt path off (on by default from this commit)
# round 12: reading refinements a layer ahead cost 8-19% on this disk (0.38 GB/s), so it is off in every row
sw_() { case $1 in tidal-off) echo "env TIDAL_FULL_AHEAD=0 $OFF ";; *) echo "env TIDAL_FULL_AHEAD=0 ";; esac; }
echo "== round $RND: $(git -C src/tidal log -1 --format=%h), tidal-off = $OFF" >> $R/live.txt
TEX="{75/68}" # round 12's best settings
three_ $R/ram.jsonl 48 16 "--base ssd --cache-mb 6200" tidal-off tidal-gpu
three_ $R/ram.jsonl 48 8 "--base ssd --cache-mb 3000" tidal-gpu tidal-off
three_ $R/ram.jsonl 48 8 "--base ssd --cache-mb 4000" tidal-c4000
