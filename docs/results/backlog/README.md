# Backlog cache and memory items (December 22)

`bench.sh` runs every bench row of this section (it needs `peakrss.py` next to it, which adds the
peak resident set size of the run to its JSON line). Each `.jsonl` line is
`{"row", "args", "result"}`, where `result` is the `tidal bench` output plus `peak_rss_mb`.

| File | What it backs |
|---|---|
| `kv_account.jsonl` | KV charged by pages held vs a fixed `--ctx` reservation (rows `A-*`, two rounds) |
| `spill.jsonl` | Incremental vs whole-KV spills (rows `B-*`) |
| `tool_wait.jsonl` | KV restore during the tool wait with simultaneous returns (rows `C-*`) and adaptive lending on short pauses (rows `D-*`), two rounds each |
| `idle_upkeep.jsonl` | Working-set refill at the start of the tool wait vs 2 steps before the return (rows `E-*`) |
