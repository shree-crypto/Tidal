# SPDX-License-Identifier: AGPL-3.0-only
# The last round on the rented test machine: the three engines again, each at its best known settings,
# twice, the second time in the other order. Its run.sh sources this file, RND = the round's number.
sw_() { :; } # Tidal as it is by default in this commit
echo "== round $RND: $(git -C src/tidal log -1 --format=%h), final three-way" >> $R/live.txt
TEX="{75/68}" LMIB="{4800/4000}" T8="--base ssd --cache-mb 3000" T16="--base ssd --cache-mb 6200" N=$RND
RND=${N}1
three_ $R/ram.jsonl 48 8 "$T8" magnitude tidal-gpu llama-gpu
three_ $R/ram.jsonl 48 16 "$T16" magnitude tidal-gpu llama-gpu
RND=${N}2
three_ $R/ram.jsonl 48 8 "$T8" llama-gpu tidal-gpu magnitude
three_ $R/ram.jsonl 48 16 "$T16" llama-gpu tidal-gpu magnitude
