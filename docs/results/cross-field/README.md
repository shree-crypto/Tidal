# Cross-field study, December 22: raw results

OLMoE-1B-7B, pack `--dense q4k --quant search` with `profile.bin`, WikiText-2 test (first 12,000
characters, 1,280 scored tokens), `tidal ppl --ctx 512 --prefix 256`, 4-bit KV, 4 threads, on the
4 vCPU cloud VM of [../../RESULTS.md](../../RESULTS.md). Runs were one at a time. Each line is
`{"tag": ..., "res": <tidal ppl or tidal bench JSON>}`; `QDONE` ends a file. The `q*.sh` scripts
are the exact commands (paths shortened to `$HOME`).

Binaries: `main` tags = `main` at c6f7c6f; `rate*`, `token*`, `defer*`, `branch-off` = the
experimental branch `xf-token-rank`; `pr-*` = this PR's binary.

| File | What it holds |
|---|---|
| `q1.jsonl` | 25 MB/token: main, branch with flags off, rate control, token ranking, deferred refinement (lag 1 and 2) |
| `q2.jsonl` | Equal-bytes checks (main at 28 MB, rate at 22.5 MB), price only, eta 1, main vs rate at 12 MB |
| `q3.jsonl` | Deferred refinement forced to wait (upper bound), token ranking repeats at top-2 and top-4 |
| `q4.jsonl` | Repeats at 12 MB/token; token ranking and entropy scaling on top of rate control; reservoir 1; 4-agent bench |
| `q5.jsonl` | main at 13.2 MB (equal bytes), reservoir only (`--rate-eta 0`), reservoir 8, rate control at top-4 |
| `q6.jsonl` | This PR's binary on and off at 12 MB; main at top-4 with equal bytes; 6 MB/token |
| `q7.jsonl` | This PR rebased onto `main` d0b18f2: off and on at 12 MB/token |

The deferred-refinement and token-ranking runs used flags that are not in this PR
(`--defer-layers`, `--refine-rank token`, `--rate-entropy`); that code is on branch `xf-token-rank`.
