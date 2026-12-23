# Task benchmark against llama.cpp (December 22)

| Path | What it holds |
|---|---|
| `tasks/` | the prompts (`tools/bench/make_tasks.py`, seed 11): tool, retrieval, code |
| `runs/<engine>/` | first build (main d7dc157 + #18, #20, #25; pack before #38): one JSONL per family from `tools/bench/run_bench.py`: generated text, token counts, prefill and decode seconds; `manifest.json` has the command, file hashes and CPU |
| `runs/tidal-2bit/first-timing/` | the first 2-bit tool and code outputs, whose timing a build overlapped (texts identical to the rerun) |
| `memory/<engine>/` | two retrieval prompts per engine; `manifest.json` holds `peak_rss_gb` |
| `score.txt`, `score.json` | `tools/bench/score_bench.py tasks runs --ref tidal-4bit` |
| `runs-after-38/<engine>/` | second build (main 8d1ac08 + #38, packs remade): Tidal 4-bit, 200 MB, Q6_K dense, alpha 1.0 scales (`--alpha 1.0`), and llama.cpp with every tensor Q4_K (`llama-quantize --pure`) |
| `score-after-38.txt`, `.json` | the second build's runs with the first build's llama.cpp Q4_K_M, `--ref tidal-4bit` |
| `runs-after-43/<engine>/`, `score-after-43.*` | third build (main f29117a, #43): Tidal 4-bit and 200 MB, llama.cpp Q4_K_M in the same slot; retrieval checks with `--kv f32` and `TIDAL_NO_PANELS=1`; `ppl-retrieval-text.txt` |
| `retrieval-96/` | 96 more retrieval prompts (`make_tasks.retrieval(96)` with seed 12): before #43, after #43, after #43 with `--kv f32`, llama.cpp Q4_K_M |

To rerun the 96 retrieval prompts on another build and score them:

```
python3 tools/bench/run_bench.py tidal --bin TIDAL --pack PACK --tasks docs/results/task-bench/retrieval-96/tasks --out OUT --name NAME --families retrieval -- --mode full --cache-mb 4000
python3 tools/bench/score_bench.py docs/results/task-bench/retrieval-96/tasks OUT
```
| `weight-error.txt` | expert weight error, Tidal 4-bit against Q4_K (`tools/bench/weight_error.py`, `examples/qerr.rs`) |
| `provenance.json` | code versions, pack and GGUF files, machine |
