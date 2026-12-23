#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Models bigger than RAM: Tidal and llama.cpp servers on the same prompt tokens under a memory cap.

  sudo python3 tools/bench/capped.py --out FILE.jsonl --tokenizer PACK/tokenizer.json --prose TEXT \\
      --cap GB --rounds 3 --cfg 'NAME|COMMAND WITH {port}' --cfg ...
  python3 tools/bench/capped.py --summary FILE.jsonl ...

Linux with cgroup v1 memory limits, as root; needs `pip install tokenizers`. Every server start is
one sample: the page cache is dropped, the process runs in its own memory cgroup (--cap in 10^9
bytes, page cache of its files included; 0: no cap), request 1 is "cold", the others are "warm".
Every request has a different prompt. Engines take turns and swap order every round. Speeds are
each engine's own timings, the first token is the client's clock, SSD bytes come from
/proc/diskstats (whole disk: run nothing else)."""
import argparse, json, os, re, shlex, socket, statistics, subprocess, threading, time, urllib.request

CG = "/sys/fs/cgroup/memory/tidal-capped"
CHAT = "User: Can you explain how a hash map works and when it is slow?\nAssistant: A hash map stores keys in buckets.\n" * 12


def disk(dev):
    for line in open("/proc/diskstats"):
        f = line.split()
        if f[2] == dev:
            return int(f[5]) * 512
    raise SystemExit(f"no disk {dev} in /proc/diskstats (--disk)")


def cpu(pid):
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")


def ask(a, port, pid, ids):
    body = {"prompt": ids, "n_predict": a.gen, "temperature": 0, "stream": True, "ignore_eos": True, "cache_prompt": False}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    marks, last, text = [(time.perf_counter(), disk(a.disk), cpu(pid))], None, ""
    with urllib.request.urlopen(req, timeout=3600) as f:
        for line in f:
            if line.startswith(b"data: {"):
                last = json.loads(line[6:])
                if not last.get("stop"):
                    if len(marks) == 1:
                        marks.append((time.perf_counter(), disk(a.disk), cpu(pid)))
                    text += last.get("content") or ""
    marks.append((time.perf_counter(), disk(a.disk), cpu(pid)))
    tm = last["timings"]
    assert tm["prompt_n"] == len(ids), tm
    (t0, d0, c0), (t1, d1, c1), (t2, d2, c2) = marks
    n = tm["predicted_n"] - 1  # the first token comes from the prompt
    return {"read_tok_s": round(len(ids) / tm["prompt_ms"] * 1e3, 2), "write_tok_s": round(n / tm["predicted_ms"] * 1e3, 3),
            "first_token_s": round(t1 - t0, 2), "ssd_mb_per_prompt_token": round((d1 - d0) / 1e6 / len(ids), 1),
            "ssd_mb_per_token": round((d2 - d1) / 1e6 / n, 1), "cpu_cores_write": round((c2 - c1) / (t2 - t1), 2), "text": text}


def sample(a, name, cmd, rnd, prompts):
    os.makedirs(CG, exist_ok=True)
    put = lambda f, v: open(f, "w").write(str(v))
    get = lambda f: int(open(f"{CG}/{f}").read())
    put("/proc/sys/vm/drop_caches", 3)
    put(CG + "/memory.force_empty", 0)
    put(CG + "/memory.limit_in_bytes", int(a.cap * 1e9) // 4096 * 4096 if a.cap else -1)
    put(CG + "/memory.max_usage_in_bytes", 0)
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    row = {"cap_gb": a.cap, "name": name, "round": rnd, "plen": a.plen, "cmd": cmd, "time": time.strftime("%FT%TZ", time.gmtime())}
    log = open(f"{a.out}.{name}.log", "ab")
    t = time.time()
    p = subprocess.Popen(shlex.split(cmd.replace("{port}", str(port))), stdout=log, stderr=log,
                         preexec_fn=lambda: put(CG + "/cgroup.procs", os.getpid()))
    peak, done, rows = [0], [], []

    def watch():  # anonymous memory: what cannot be dropped and read again
        while not done:
            peak[0] = max(peak[0], int(re.search(r"\ntotal_rss (\d+)", open(CG + "/memory.stat").read())[1]))
            time.sleep(.25)
    threading.Thread(target=watch, daemon=True).start()
    try:
        while True:
            if p.poll() is not None:
                raise RuntimeError(f"exited {p.returncode}")
            if time.time() - t > 600:
                raise RuntimeError("no start in 600 s")
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).status == 200:
                    break
            except OSError:
                time.sleep(.2)
        row["load_s"] = round(time.time() - t, 1)
        for i, ids in enumerate(prompts):
            r = ask(a, port, p.pid, ids)
            rows.append({**row, "state": "warm" if i else "cold", **r, "peak_gb": round(get("memory.max_usage_in_bytes") / 1e9, 2), "peak_private_gb": round(peak[0] / 1e9, 2)})
    except Exception as e:  # an engine that does not fit is a result too
        rows.append({**row, "error": repr(e)})
    finally:
        done.append(1); p.kill(); p.wait(); log.close()
    with open(a.out, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
            print({k: v for k, v in r.items() if k not in ("cmd", "text", "time")}, flush=True)


def summary(files):
    g = {}
    for f in files:
        for line in open(f):
            r = json.loads(line)
            if "error" in r:
                print("error:", r["cap_gb"], r["name"], r["error"])
            else:
                g.setdefault((r["cap_gb"], r["name"]), {"cold": [], "warm": []})[r["state"]].append(r)
    cell = lambda rs, k: f"{statistics.median(r[k] for r in rs):.1f} ({min(r[k] for r in rs):.1f}-{max(r[k] for r in rs):.1f})"
    print("| cap GB | engine | requests | write tok/s | write, cold | read tok/s | first token s | SSD MB/token | private GB |\n|--:|---|--:|--:|--:|--:|--:|--:|--:|")
    for (cap, name), v in sorted(g.items(), key=lambda x: (-(x[0][0] or 1e9), x[0][1])):
        w, c = v["warm"], v["cold"]
        print(f"| {cap or 'none'} | {name} | {len(w)} | {cell(w, 'write_tok_s')} | {cell(c, 'write_tok_s')} | {cell(w, 'read_tok_s')} | {cell(w, 'first_token_s')} | {cell(w, 'ssd_mb_per_token')} | {max(r['peak_private_gb'] for r in w + c)} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", nargs="+"); ap.add_argument("--out"); ap.add_argument("--tokenizer"); ap.add_argument("--prose")
    ap.add_argument("--cfg", action="append", default=[]); ap.add_argument("--cap", type=float, default=0); ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--reqs", type=int, default=3); ap.add_argument("--gen", type=int, default=64); ap.add_argument("--plen", type=int, default=128); ap.add_argument("--disk", default="vda")
    a = ap.parse_args()
    if a.summary:
        return summary(a.summary)
    if not (a.out and a.tokenizer and a.prose and a.cfg):
        ap.error("--out, --tokenizer, --prose and --cfg are needed")
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(a.tokenizer)
    tk = tk.compile() if hasattr(tk, "compile") else tk  # tokenizers 1.x
    prose = open(a.prose, encoding="utf-8").read()
    texts = [prose[2000:], prose[40000:], open(os.path.abspath(__file__)).read()[600:], prose[80000:], CHAT][:a.reqs]
    prompts = [tk.encode(s[:a.plen * 12], add_special_tokens=False).ids[:a.plen] for s in texts]
    assert all(len(p) == a.plen for p in prompts), "--prose is too short"
    cfgs = [c.split("|", 1) for c in a.cfg]
    for r in range(a.rounds):
        for name, cmd in cfgs if r % 2 == 0 else cfgs[::-1]:
            sample(a, name, cmd, r, prompts)


if __name__ == "__main__":
    main()
