# SPDX-License-Identifier: AGPL-3.0-only
# Which rows the rented test machine times when it picks up a new commit of this branch; its run.sh
# sources this file, with RND = the round's number. "tidal-off" is the same build with the new change
# switched off: with each speed change, put its switch below.
OFF="TIDAL_FULL_AHEAD=0"
sw_() { [ $1 = tidal-off ] && echo "env $OFF "; }
echo "== round $RND: $(git -C src/tidal log -1 --format=%h), tidal-off = $OFF" >> $R/live.txt
TEX="{68/52}" # as in the first rounds
three_ $R/ram.jsonl 48 8 "$(opt 8)" tidal-gpu tidal-off
three_ $R/ram.jsonl 48 16 "$(opt 16)" tidal-off tidal-gpu
TEX="{75/68}" # the most that fits in 8 GB, where llama.cpp also takes the most that fits
three_ $R/ram.jsonl 48 8 "$(opt 8)" tidal-gpu
three_ $R/ram.jsonl 48 16 "$(opt 16)" tidal-gpu
