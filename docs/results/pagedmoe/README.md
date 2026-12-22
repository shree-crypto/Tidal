# PagedMoE techniques, raw results (December 22)

Same 4 vCPU VM as the rest of `docs/results`, OLMoE-1B-7B, pack `--dense q4k --quant search`,
4 threads. Text: the first 12,000 characters of WikiText-2 test, context 512, the second half of
each window scored (1,280 tokens). The scripts that produced these files are here too (paths are
those of the test VM).

Binaries, by the `bin` field of each line:

- `tidal-before`: main at 63dc515 (before this change).
- `tidal-after`: the first version, with base tables (branch `pagedmoe-base-tables`).
  `TIDAL_NO_BASE_LUT=1` switches the tables off; its profile scores were computed with tables on.
- `tidal-final`: the merged version (no tables; profile rebuilt with it, `profile-final.json`).

| File | What it holds |
|---|---|
| `ppl.jsonl` | one line per perplexity run: row label, binary, environment, arguments, `tidal ppl` output |
| `speed.txt` | `tidal run` speed lines, before and after, 3 alternating rounds per setting |
| `profile.json`, `profile-final.json` | `tidal profile` summaries (score spread) for the two builds |
| `base_mse.txt` | base-plane weight error with midpoint vs tables, 64 sampled experts |
