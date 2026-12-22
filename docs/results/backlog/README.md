# Backlog cache and memory items (December 22)

`bench.sh` runs every bench row of this section (it needs `peakrss.py` next to it, which adds the
peak resident set size of the run to its JSON line). Each `.jsonl` line is
`{"row", "args", "result"}`, where `result` is the `tidal bench` output plus `peak_rss_mb`.

`bench2.sh` runs the `cosched.jsonl` rows; its `--kv-async` rows need the code as it was at commit 441efb2.

| File | What it backs |
|---|---|
| `kv_account.jsonl` | KV charged by pages held vs a fixed `--ctx` reservation (rows `A-*`, two rounds) |
| `spill.jsonl` | Incremental vs whole-KV spills (rows `B-*`) |
| `tool_wait.jsonl` | First version of the background KV read (`--kv-prefetch`, since removed) with simultaneous returns (rows `C-*`) and adaptive lending on short pauses (rows `D-*`), two rounds each |
| `cosched.jsonl` | Merged code: restore at resume vs #24's early KV restore vs the background read (`--kv-async`, since removed), simultaneous (rows `F-*`) and staggered returns (rows `H-*`, two rounds); adaptive lending rerun (rows `G-*`) |
| `idle_upkeep.jsonl` | Working-set refill at the start of the tool wait vs 2 steps before the return (rows `E-*`) |
