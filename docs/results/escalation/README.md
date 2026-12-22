# Selective escalation (December 22)

OLMoE-1B-7B, Q8 dense pack, this VM, 4 threads, commit of branch `selective-escalation`.

| File | What it holds |
|---|---|
| `tool_calls_raw.jsonl` | `tidal tasks --tasks tools/tasks/tool_calls.jsonl --prompt-file tools/tasks/tool_prompt.txt --pod 0.5,0.9 --cache-mb 4000`: per task the 2-bit, 4-bit, selective and per-step outputs, check results, token counts and seconds |
| `cost_q2.jsonl`, `cost_q4ram.jsonl`, `cost_q4ssd.jsonl` | `tidal gen` on 21 of the tool prompts (first skipped: it prefills the shared prompt) at 2-bit, 4-bit in RAM (cache 4000 MB) and 4-bit from the SSD (cache 200 MB) |
| `cost_q4_from_ssd.json`, `cost_q4_in_ram.json` | per-token seconds from those, for `score.py --cost` |
| `score_*.txt`, `score_*.json` | `tools/tasks/score.py` output, measured (in RAM) and modeled with 4-bit from the SSD |
