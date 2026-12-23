# ESPA techniques (December 23)

Raw data for [ESPA techniques](../../RESULTS.md#espa-techniques-december-23). 4 vCPU cloud VM,
OLMoE-1B-7B, 4 threads, against main 53fd736. The scripts hold the VM's paths.

| File | What it holds |
|---|---|
| `long-chat.jsonl` | One line per turn from `tools/bench/long_chat.py`; `run` names the setting. `chat.sh` starts the server and `chat.jinja` is its template |
| `pre.jsonl` (`pre.sh`) | Prefill with `--prefill-ahead` off and on |
| `pre-v1.jsonl` | The same with the first rule, which read ahead even when the cache couldn't hold two layers |
| `experts.jsonl` (`experts.sh`) | `--max-experts` speed and perplexity |
| `tasks-score.txt` | The task benchmark with 8 (`experts-0`), 6 and 5 experts |
| `moved-*.jsonl` | Moving KV after a cut (`moved`) against reading again (`cold`): one lookup or text per line. Prompts from `make_cases.py` |

Moved KV, anchor slots and rescaled weights were scratch builds whose code isn't in the tree;
for the last two only the figures in RESULTS.md were kept.
