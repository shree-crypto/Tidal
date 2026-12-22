# Channel-bundle results (December 22 2026)

Raw outputs behind [docs/BUNDLES.md](../../BUNDLES.md). One 4-core Linux cloud VM, OLMoE-1B-7B,
WikiText-2. Scripts use the paths of that VM (`/home/user/...`); the lab binary is
`crates/tidal-cli/examples/channel_bundles.rs`.

- `iobench.jsonl`: O_DIRECT read latency and throughput per request size, queue depth 1 and 4.
- `trace_c200_r2.jsonl.gz`: real Tidal decode, per token: layer start times, routes, look-ahead
  predictions, plane state of each routed expert at its layer.
- `grid*.jsonl` (scripts `grid*.sh`): simulator runs, one JSON line each (policy, routing, device,
  perplexity, KL to exact 4-bit, MB/token, refined fractions). `grid0` holds the first two runs.
- `jitter_summary.json` (from `jitter_analysis.py`): decision and output changes under I/O jitter.
- `eng.jsonl`, `eng_eqbytes.jsonl` (`eng.sh`): `tidal ppl` on the plain and bundle packs.
- `speed3.jsonl` (before rebase), `speed4.jsonl` (after): alternating decode-speed runs.
