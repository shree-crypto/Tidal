#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Task-level benchmark runner: the same prompts through Tidal and llama.cpp, matched constraints.

usage (--families tool,code,retrieval picks families; default all):
  run_bench.py tidal  --bin TIDAL --pack PACK --tasks DIR --out DIR --name NAME [-- extra tidal args]
  run_bench.py llama  --server LLAMA_SERVER --gguf FILE --tokenizer tokenizer.json --tasks DIR
                      --out DIR --name NAME [--threads 4] [--ctx 4096]

Matched: identical prompt token ids (llama.cpp gets Tidal's ids, so neither adds a BOS the other
lacks), greedy, the same max tokens and stop string, 4 threads, and prompt-prefix reuse on in
both (Tidal's prefix cache, llama.cpp's cache_prompt). Each run writes OUT/NAME/<family>.jsonl
(one line per prompt: id, text, token counts, seconds) and OUT/NAME/manifest.json (commands,
versions, file hashes, CPU)."""
import hashlib, json, os, platform, resource, subprocess, sys, time, urllib.request

FAMILIES = ("tool", "code", "retrieval")


def families():
    f = arg("--families")
    return tuple(f.split(",")) if f else FAMILIES


def arg(name, default=None):
    a = sys.argv
    return a[a.index(name) + 1] if name in a else default


def sha256(path, cap=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def git_rev(path):
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def cpu():
    try:
        for l in open("/proc/cpuinfo"):
            if l.startswith("model name"):
                return l.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def run_tidal(out_dir, tasks, extra):
    bin_, pack = arg("--bin"), arg("--pack")
    cmds = []
    for fam in families():
        cmd = [bin_, "gen", "--pack", pack, "--prompts", os.path.join(tasks, f"{fam}.jsonl"),
               "--out", os.path.join(out_dir, f"{fam}.jsonl"), "--threads", "4"] + extra
        cmds.append(cmd)
        subprocess.run(cmd, check=True, stderr=open(os.path.join(out_dir, f"{fam}.log"), "w"))
    return {"engine": "tidal", "commands": cmds, "bin_rev": git_rev(os.path.dirname(os.path.dirname(os.path.dirname(bin_)))),
            "pack": pack, "pack_files": {f: sha256(os.path.join(pack, f)) for f in ("tidal.json", "dense.bin", "base.bin", "low.bin")}}


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


def run_llama(out_dir, tasks):
    from tokenizers import Tokenizer  # same tokenizer.json as the Tidal pack
    tk = Tokenizer.from_file(arg("--tokenizer"))
    tk = tk.compile() if hasattr(tk, "compile") else tk  # tokenizers 1.x encodes from a compiled tokenizer
    server, gguf = arg("--server"), arg("--gguf")
    port = int(arg("--port", "8089"))
    cmd = [server, "-m", gguf, "-t", arg("--threads", "4"), "-c", arg("--ctx", "4096"), "--port", str(port),
           "-np", "1", "--no-warmup"]
    log = open(os.path.join(out_dir, "server.log"), "w")
    p = subprocess.Popen(cmd, stdout=log, stderr=log)
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except Exception:
                time.sleep(1)
        for fam in families():
            with open(os.path.join(out_dir, f"{fam}.jsonl"), "w") as f:
                for l in open(os.path.join(tasks, f"{fam}.jsonl")):
                    t = json.loads(l)
                    ids = tk.encode(t["prompt"], add_special_tokens=False).ids
                    t0 = time.time()
                    r = post(f"http://127.0.0.1:{port}/completion", {
                        "prompt": ids, "n_predict": t["max_tokens"], "temperature": 0, "top_k": 1,
                        "stop": [t["stop"]], "cache_prompt": True, "seed": 0, "samplers": ["top_k"]})
                    wall = time.time() - t0
                    tm = r.get("timings", {})
                    f.write(json.dumps({"id": t["id"], "text": r["content"], "prompt_tokens": len(ids),
                                        "reused_tokens": len(ids) - tm.get("prompt_n", len(ids)),
                                        "gen_tokens": tm.get("predicted_n"), "prefill_secs": tm.get("prompt_ms", 0) / 1e3,
                                        "decode_secs": tm.get("predicted_ms", 0) / 1e3, "wall_secs": wall}) + "\n")
                    f.flush()
    finally:
        p.terminate()
        p.wait()
    return {"engine": "llama.cpp", "commands": [cmd], "llama_rev": git_rev(os.path.dirname(os.path.dirname(os.path.dirname(server)))),
            "gguf": os.path.basename(gguf), "gguf_sha256": sha256(gguf)}


def main():
    which = sys.argv[1]
    tasks, out, name = arg("--tasks"), arg("--out"), arg("--name")
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    extra = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    t0 = time.time()
    m = run_tidal(d, tasks, extra) if which == "tidal" else run_llama(d, tasks)
    # peak resident memory of the engine process (the largest child waited for), in GB
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6
    m.update({"name": name, "cpu": cpu(), "peak_rss_gb": peak, "families": families(), "threads": 4, "seconds": time.time() - t0,
              "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "tasks": {f: sha256(os.path.join(tasks, f"{f}.jsonl")) for f in families()}})
    json.dump(m, open(os.path.join(d, "manifest.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
