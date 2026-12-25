# SPDX-License-Identifier: AGPL-3.0-only
# How many experts a token may swap into the GPU (TIDAL_GPU_PROMOTE_MAX: 4 by default, 1, 0), with the
# up-front fill on; the rented test machine's run.sh sources this file, RND = the round's number.
# The fill goes by round 16's counts (untimed prompts of the same kinds as the timed: the favourable case).
sw_() { echo "env TIDAL_FILL=1 TIDAL_GPU_PROMOTE_MAX=${1#tidal-swap} "; }
U=packs/q36/usage.u32 N=$RND TEX="{75/68}" T8="--base ssd --cache-mb 3000" T16="--base ssd --cache-mb 6200"
echo "== round $RND: $(git -C src/tidal log -1 --format=%h), experts swapped in per token: 4, 1, 0" >> $R/live.txt
counts_() { # answers six prompts with the whole machine and keeps the counts they leave
  local p; rm -f $U; pkill -9 -x tidal; sleep 1
  TIDAL_FILL=1 $T serve --slots 1 --lending off --deadline-s 3600 --ctx 2048 --kv f32 --threads $TH --pack packs/q36 --port 18099 ${COUNT_OPTS:---mode full --gpu-graph on --gpu-ctx 2048 --gpu-experts 75 --base ssd --cache-mb 6200} > $R/counts.log 2>&1 & p=$!
  python3 - <<'P'
import json, time, urllib.request
prose = open("prose.txt", encoding="utf-8").read(); q = "Summarize this text in three sentences.\n\n"
part = lambda f: prose[int(len(prose) * f):][:1800].strip()  # the timed summary reads characters 2000 to 3800
asks = ["Explain in plain words how a bicycle stays upright while it moves, and what the rider does without noticing.",
        "Write a Python function that walks a folder of JSON log files and counts the errors per hour. Skip broken files and say which. Then explain it.",
        q + part(.4), "Explain in plain words why bread rises, and what goes wrong when the dough is too warm.",
        "Write a Python class for a small least-recently-used cache with a size limit, with tests. Then explain it.", q + part(.7)]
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
  kill $p; wait $p; cp $U counts.u32 && ls -l counts.u32; }
row_() { # RAM ENGINE: every start gets the same counts; none starts after 16:10 UTC, as the machine powers off at 16:25
  [ $(date -u +%H%M) -lt ${LAST:-1611} ] || { echo "SKIP $1 GB $2: no time left" >> $R/live.txt; return 0; }
  cp counts.u32 $U
  three_ $R/ram.jsonl 48 $1 "$([ $1 = 8 ] && echo "$T8" || echo "$T16")" $2; grep -h "^fill:" $R/ram.jsonl.$2.log | tail -n 1 >> $R/live.txt; }
[ -s counts.u32 ] || counts_ >> $R/live.txt 2>&1 || { echo "no counts, no round" >> $R/live.txt; return 1; }
ls -l counts.u32 >> $R/live.txt
row_ 16 tidal-swap4; row_ 16 tidal-swap1; row_ 16 tidal-swap0
RND=${N}2; row_ 16 tidal-swap0
RND=$N; row_ 8 tidal-swap0; row_ 8 tidal-swap4
