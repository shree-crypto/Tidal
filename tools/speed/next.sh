# SPDX-License-Identifier: AGPL-3.0-only
# No swaps while writing (TIDAL_GPU_PROMOTE_MAX=0) away from the favourable case: with counts from other
# kinds of prompts than the timed ones (stories, mathematics, law, translation; "other"), and with
# no counts at all, so no up-front fill ("bare"). Sourced by the rented test machine's run.sh, RND = the round's number.
sw_() { echo "env TIDAL_FILL=1 TIDAL_GPU_PROMOTE_MAX=0 "; }
U=packs/q36/usage.u32 TEX="{75/68}" T8="--base ssd --cache-mb 3000" T16="--base ssd --cache-mb 6200"
echo "== round $RND: $(git -C src/tidal log -1 --format=%h), no swaps, counts from other kinds of prompts or none" >> $R/live.txt
counts_() { # answers six prompts with the whole machine and keeps the counts they leave
  local p; rm -f $U; pkill -9 -x tidal; sleep 1
  TIDAL_FILL=1 $T serve --slots 1 --lending off --deadline-s 3600 --ctx 2048 --kv f32 --threads $TH --pack packs/q36 --port 18099 ${COUNT_OPTS:---mode full --gpu-graph on --gpu-ctx 2048 --gpu-experts 75 --base ssd --cache-mb 6200} > $R/counts.log 2>&1 & p=$!
  python3 - <<'P'
import json, time, urllib.request
prose = open("prose.txt", encoding="utf-8").read(); q = "Summarize this text in three sentences.\n\n"
part = lambda f: prose[int(len(prose) * f):][:1800].strip()  # the timed summary reads characters 2000 to 3800
asks = ["Écris une courte histoire sur un phare abandonné et la femme qui le rallume.",
        "Prove that the square root of 2 is irrational, then solve 3x^2 - 7x + 2 = 0 step by step.",
        "एक किसान और उसके बैल की छोटी कहानी लिखो।",
        "Write a contract clause about late delivery and damages, then a counter-offer from the buyer.",
        "Translate into Spanish and German: The meeting moved to Thursday because the hall was flooded.",
        "Write a dialogue in verse between the sea and a lighthouse keeper."]
tpl = "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n"
def ask(text, n):
    b = json.dumps({"prompt": tpl % text, "max_tokens": n, "temperature": 0, "stream": True, "ignore_eos": True, "cache_prompt": False}).encode()
    with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18099/completion", b, {"Content-Type": "application/json"}), timeout=600) as f:
        return sum(1 for l in f if l.startswith(b"data: {"))
for i in range(120):
    try: urllib.request.urlopen("http://127.0.0.1:18099/health", timeout=2); break
    except urllib.error.HTTPError: break
    except Exception: time.sleep(1)
print("counts from", sum(ask(x, 250) for x in asks), "written tokens")
P
  kill $p; wait $p; cp $U other.u32 && ls -l other.u32; }
row_() { # RAM ENGINE: none starts after 16:10 UTC, as the machine powers off at 16:25
  [ $(date -u +%H%M) -lt ${LAST:-1611} ] || { echo "SKIP $1 GB $2: no time left" >> $R/live.txt; return 0; }
  rm -f $U; [ $2 = tidal-other ] && cp other.u32 $U
  three_ $R/ram.jsonl 48 $1 "$([ $1 = 8 ] && echo "$T8" || echo "$T16")" $2; grep -h "^fill:" $R/ram.jsonl.$2.log | tail -n 1 >> $R/live.txt; }
counts_ >> $R/live.txt 2>&1 && { row_ 16 tidal-other; row_ 8 tidal-other; }
row_ 16 tidal-bare; row_ 8 tidal-bare
