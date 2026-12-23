# Raw result files

All files come from the 4 vCPU cloud VM described in [../RESULTS.md](../RESULTS.md), OLMoE-1B-7B.
`.jsonl` files hold one JSON object per run, as printed by `tidal bench` or `tidal ppl`; a line
`DONE` ends some files. `.txt` files hold one line per run: the setting, then decode tok/s, then
(for Tidal) SSD MB per token and the share of top experts that ran refined.

| File | What it backs |
|---|---|
| `parity.txt` | Parity table (Tidal vs Hugging Face transformers) |
| `ppl.jsonl`, `ppl2.jsonl`, `ppl3.jsonl` | Quality table (WikiText-2, 1,792 scored tokens) |
| `ab_tidal_vs_llamacpp.txt` | Speed table, Tidal vs llama.cpp, all in RAM (three alternating rounds) |
| `llama_bench.txt` | llama.cpp speed before the optimization round (25.6 tok/s) |
| `bench_v2.jsonl` | Single-agent modes; the last four lines are the memory-lending table |
| `new_round.jsonl` | Round 3: shared-prefix KV (first three lines), Q8 vs Q4_K dense (last six, alternating) |
| `ppl_llstyle.jsonl`, `qsearch.jsonl` | Round 3 perplexity, scored like `llama-perplexity` (1,280 tokens) |
| `ab2.txt` | Round 3 in-RAM speed vs llama.cpp (first twelve lines); the `cg-` lines are a discarded bigger-than-RAM run |
| `cg2.txt` | Bigger than RAM (3.2 GB cgroup), Tidal vs llama.cpp |
| `pagedmoe/` | PagedMoE techniques (December 22); see [pagedmoe/README.md](pagedmoe/README.md) |
| `six_priority.jsonl`, `six_tool.jsonl` | Six techniques: agent priority, forecast and restore speed and SSD (two rounds each) |
| `six_quality.jsonl` | Six techniques: per-agent perplexity with `--force-text` (one run each) |
| `six_bench_ref.jsonl` | Exact-mode bench runs used as references |
| `six_tail.jsonl` | Tail prefill perplexity |
| `six_floor.jsonl`, `six_floor_nossd.jsonl` | Sensitivity floor, with and without SSD reads |
| `six_power.jsonl` | Power- and heat-aware budget with faked readings |
| `six_au_prio.jsonl`, `six_au_resume.jsonl`, `six_au_fc.jsonl` | Audit follow-up: starvation cap, missed and overlapping returns, forecast vs LRU, mass and lookahead |
| `six_recheck.jsonl` | Six techniques: priority, forecast and restore rechecked on the PagedMoE defaults |
| `cross-field/` | Rate control and the other cross-field techniques (December 22); see [cross-field/README.md](cross-field/README.md) |
| `guess-ahead/` | Guessing ahead: `tidal gen` output per task, `FAMILY.DRAFT.ROUND.jsonl` |
| `missed/` | Three techniques from the December 22 paper sweep, tried and dropped (`ppl.jsonl`, `ppl.sh`) |
| `bench.jsonl`, `bench_single.jsonl` | Earlier runs before the kernel work (AVX2 only); kept for history, not cited |
| `cpu-kernels/` | CPU kernel options (December 22); see [cpu-kernels/README.md](cpu-kernels/README.md) |
| `ram-speed/` | In-RAM speed against llama.cpp (December 22): `ab-*.txt` alternating runs (`ab.sh`), `before-now.txt` (`rambench`), `llama-amx.txt`, `fetch-ctx1024.txt` (`fetch` prefetches weights, `fetch2` also attention), `fetch-ahead.txt` (`rb-new` before, `rb-fetch` with prefetching), `long-prompts.txt` (prompts of 512 to 4,096 tokens), `kv-formats.txt` (KV formats, long prompts on Marco-Nano), `memory-read.txt`, `quality.jsonl`, `capped.txt` (`capped.sh`) |
| `big-model-dec23/` | Models bigger than memory (December 23, development build): Qwen3-Next-80B on 16.9 GB (`res80*.jsonl`, `ppl80*`, `cfg80.txt`, `sum.py` makes `summary80.md`), disk speed, Bienenelfe-Mini in RAM and at 5 GB |
| `big-model-dec23/qwen3-30b.jsonl`, `ppl30*` | Qwen3-30B-A3B at 6 GB, 12 GB and no limit (`tools/bench/capped.py --summary` makes the table); `ppl30.jsonl` is `tidal ppl`, `ppl30-llama.txt` is `llama-perplexity` |
| `escalation/` | Selective escalation (December 22): raw `tidal tasks` output, per-token costs, scores |
| `espa/` | Techniques from the ESPA paper (December 23); see [espa/README.md](espa/README.md) |
| `task-bench/` | Task benchmark against llama.cpp (December 22); see [task-bench/README.md](task-bench/README.md) |

Not backed by a file here (the output was not saved): the Qwen3-MoE parity row, the two Round 3
perplexities 7.85 and 8.32, and the per-change rows of the optimization table.
