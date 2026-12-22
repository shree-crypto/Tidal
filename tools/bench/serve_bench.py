# SPDX-License-Identifier: AGPL-3.0-only
"""Measure a running `tidal serve`: one request, four at once, and an agent's second turn with
and without its session. Standard library only.

usage: python3 serve_bench.py [--url http://127.0.0.1:8080] [--tokens 128] [--out FILE.json]
Start the server with greedy-friendly options, for example
  tidal serve --pack PACK --slots 4 --threads 4
"""
import argparse, json, threading, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8080")
ap.add_argument("--tokens", type=int, default=128)
ap.add_argument("--out")
a = ap.parse_args()

PROMPTS = [
    "The history of tea in Darjeeling begins in the 1840s, when",
    "A short guide to keeping bees in a cold mountain climate:",
    "Rust's ownership rules can be explained in three sentences.",
    "The main differences between a monsoon and a cyclone are",
]

def post(path, body):
    req = urllib.request.Request(a.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)

def stream(prompt, out):
    """Streamed /completion: wall time, time to first token, and the final event."""
    body = {"prompt": prompt, "n_predict": a.tokens, "stream": True, "ignore_eos": True}
    req = urllib.request.Request(a.url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = None; last = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            if line.startswith(b"data: "):
                ev = json.loads(line[6:])
                if first is None and ev.get("tokens"):
                    first = time.perf_counter() - t0
                last = ev
    out.append({"wall_s": time.perf_counter() - t0, "ttft_s": first, "final": last})

res = {"tokens": a.tokens, "health_before": json.load(urllib.request.urlopen(a.url + "/health"))}
post("/completion", {"prompt": PROMPTS[0], "n_predict": 8})  # warm-up
one = []; stream(PROMPTS[0], one)
res["single"] = one[0]
many = []
ts = [threading.Thread(target=stream, args=(p, many)) for p in PROMPTS]
t0 = time.perf_counter()
for t in ts: t.start()
for t in ts: t.join()
res["four_wall_s"] = time.perf_counter() - t0
res["four"] = many
res["four_tokens_per_s"] = 4 * a.tokens / res["four_wall_s"]
res["single_tokens_per_s"] = a.tokens / one[0]["wall_s"]

# an agent: a long first turn, a tool result, then the second turn with and without its session
system = "You are a field assistant for tea estates. " * 40
turn1 = [{"role": "system", "content": system}, {"role": "user", "content": "Plan today's plucking rounds."}]
r1 = post("/v1/chat/completions", {"messages": turn1, "max_tokens": 64, "temperature": 0, "ignore_eos": True, "session_id": "bench"})
turn2 = turn1 + [r1["choices"][0]["message"], {"role": "user", "content": "Tool result: rain expected at 2 PM in the upper sections."}]
body2 = {"messages": turn2, "max_tokens": 32, "temperature": 0, "ignore_eos": True}
time.sleep(0.5)  # let the slot park
t = time.perf_counter(); warm = post("/v1/chat/completions", dict(body2, session_id="bench")); warm_s = time.perf_counter() - t
t = time.perf_counter(); cold = post("/v1/chat/completions", body2); cold_s = time.perf_counter() - t
res["agent"] = {
    "turn2_prompt_tokens": warm["usage"]["prompt_tokens"],
    "turn2_cached_tokens": warm["usage"]["prompt_tokens_details"]["cached_tokens"],
    "turn2_with_session_s": warm_s, "turn2_cold_s": cold_s,
    "same_reply": warm["choices"][0]["message"]["content"] == cold["choices"][0]["message"]["content"],
}
res["health_after"] = json.load(urllib.request.urlopen(a.url + "/health"))
print(json.dumps({k: res[k] for k in ["single_tokens_per_s", "four_tokens_per_s", "agent"]}, indent=1))
print("ttft single %.3fs, four %s" % (one[0]["ttft_s"], [round(m["ttft_s"], 3) for m in many]))
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
