#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Time to the first token in an agent's conversation that has outgrown the context.

usage: long_chat.py URL TEXT.txt --who client|server [--turns 14] [--pause 5] [--ctx 2048] [--agents 1]

Each agent talks to `tidal serve` in its own session with a full history. Every turn sends a tool result, waits for a
24-token reply and then pauses, as an agent running a tool does. `--who client`: the client drops
its oldest turns until the rest fits, on every turn (what Ollama and LangChain do by default).
`--who server`: it sends everything and the server trims (start it with `--trim-to 0.6`). Prints one
JSON line per turn and a summary. The server needs `--max-tokens 64` and the same `--ctx`.
"""
import argparse, json, statistics, threading, time, urllib.request

a = argparse.ArgumentParser()
a.add_argument("url"), a.add_argument("text")
a.add_argument("--who", choices=["client", "server"], required=True)
a.add_argument("--turns", type=int, default=14)
a.add_argument("--pause", type=float, default=5)
a.add_argument("--ctx", type=int, default=2048)
a.add_argument("--agents", type=int, default=1)
a = a.parse_args()
words = open(a.text, encoding="utf-8").read().split()
size = lambda m: 8 + int(len(m["content"].split()) * 1.45)  # tokens, a little high


def ask(msgs, session):
    body = {"messages": msgs, "max_tokens": 24, "temperature": 0, "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True}, "session_id": session}
    req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode())
    t, first, out, use = time.time(), None, "", {}
    for line in urllib.request.urlopen(req):
        if not line.startswith(b"data: {"):
            continue
        ev = json.loads(line[6:])
        use = ev.get("usage") or use
        for c in ev["choices"]:
            if c["delta"].get("content"):
                first = first or time.time() - t
                out += c["delta"]["content"]
    return out, first, use


def agent(k, rows, ready):
    at = k * 20000  # each agent reads its own part of the text

    def text(n):
        nonlocal at
        at += n
        return " ".join(words[at - n:at])

    msgs = [{"role": "system", "content": "You help with a long report. " + text(60)},
            {"role": "user", "content": "Read these notes with me. " + text(30)}]
    while sum(map(size, msgs)) < 0.85 * a.ctx:
        msgs += [{"role": "assistant", "content": text(20)}, {"role": "user", "content": text(90)}]
    # the history itself: not counted
    msgs.append({"role": "assistant", "content": ask(msgs, f"agent{k}")[0]})
    ready.wait()
    for turn in range(a.turns):
        time.sleep(a.pause)
        msgs.append({"role": "user", "content": text(90)})
        if a.who == "client":
            while sum(map(size, msgs)) > a.ctx - 64:
                del msgs[2:4]
        reply, first, use = ask(msgs, f"agent{k}")
        msgs.append({"role": "assistant", "content": reply})
        r = {"agent": k, "turn": turn, "first_token_s": round(first, 3), "prompt": use["prompt_tokens"],
             "cached": use["prompt_tokens_details"]["cached_tokens"],
             "dropped": use.get("tidal_dropped_messages", 0)}
        rows.append(r)
        print(json.dumps(r), flush=True)


rows, ready = [], threading.Barrier(a.agents)
ts = [threading.Thread(target=agent, args=(k, rows, ready)) for k in range(a.agents)]
[t.start() for t in ts], [t.join() for t in ts]
f = [r["first_token_s"] for r in rows]
print(json.dumps({"who": a.who, "agents": a.agents, "pause_s": a.pause, "mean_first_token_s": round(statistics.mean(f), 3),
                  "median_s": round(statistics.median(f), 3), "worst_s": max(f),
                  "prefilled_tokens": sum(r["prompt"] - r["cached"] for r in rows)}))
