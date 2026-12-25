# SPDX-License-Identifier: AGPL-3.0-only
# Rows for the up-front fill (TIDAL_FILL=1) on the rented test machine; its run.sh sources this file,
# RND = the round's number. The counts the fill goes by come from an untimed run on other prompts of
# the same kinds as the timed ones (two questions, two coding asks, two summaries): the favourable case.
sw_() { [ $1 = tidal-fill ] && echo "env TIDAL_FILL=1 "; }
U=packs/q36/usage.u32 N=$RND TEX="{75/68}" T8="--base ssd --cache-mb 3000" T16="--base ssd --cache-mb 6200"
echo "== round $RND: $(git -C src/tidal log -1 --format=%h), up-front fill" >> $R/live.txt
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
row_() { # RAM ENGINE: each filled start gets the untimed run's counts, not those of an earlier timed one
  rm -f $U; [ $2 = tidal-fill ] && cp counts.u32 $U
  three_ $R/ram.jsonl 48 $1 "$([ $1 = 8 ] && echo "$T8" || echo "$T16")" $2; grep -h "^fill:" $R/ram.jsonl.$2.log | tail -n 1 >> $R/live.txt; }
counts_ >> $R/live.txt 2>&1 || { echo "no counts, no round" >> $R/live.txt; tail -n 5 $R/counts.log >> $R/live.txt; return 1; }
row_ 8 tidal-gpu; row_ 8 tidal-fill; row_ 16 tidal-gpu; row_ 16 tidal-fill
RND=${N}2; row_ 8 tidal-fill; row_ 16 tidal-fill
