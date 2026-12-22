# CPU kernel options (December 22)

OLMoE-1B-7B, Q8 dense pack (`--dense q8`, profiled), every refinement in RAM, 4 threads, this VM.

| File | What it holds |
|---|---|
| `main_vs_branch.jsonl` | `tidal run --mode full --cache-mb 4000 --n 128`, main and this branch alternating, six rounds |
| `fused_qkv_ab.jsonl` | `examples/fwdbench`: shared vs separate q/k/v quantisation, alternating inside one process |
| `row_split_ab_top8.jsonl` | the row-split experiment (branch `row-split-experiment`), top-8; the last four lines add a 128-token exact prefill |
| `row_split_ab_top2.jsonl` | the same with the pack's `top_k` edited to 2 (copied from the terminal; the run did not write a file) |
