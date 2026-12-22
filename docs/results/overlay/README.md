# Weight repair overlay runs (December 22)

OLMoE-1B-7B, `--dense q4k --quant search` pack. Calibration: first 4,096 tokens of WikiText-2
train. Every `*.jsonl` line is one `tidal ppl` (or `tidal overlay` for `builds.jsonl`) result with
a `run` label:

- `base_wiki12k.jsonl`: `--mode base`, first 12,000 characters of WikiText-2 test, ctx 512,
  prefix 256 (1,280 scored tokens). `p_base_X` uses overlay X; `base`, `full`, `t2_300` are the
  plain baselines (base planes, exact 4-bit, top-2 with a 300 MB cache).
- `base_heldout.jsonl`: same, characters 12,000 to 80,000 of WikiText-2 test, `--max-tokens 8192`
  (4,096 scored tokens).
- `same_ram_ssd.jsonl`, `same_ram_nossd.jsonl`: Tidal mode, `--budget-mb 25` and `0`, cache, floor
  and overlay sizes in the run names (`c` cache MB, `f` floor MB, `s64a` = 64 MB over gate, up and
  down, `s64am` = the same aimed by a 236 MB miss trace, `s16a` = 16 MB).
- `speed.txt`: decode tok/s, base planes only, overlay off vs 64 MB, alternating.
- `offline.py`, `shared.py`, `offline.json`, `shared.txt`: error removed per byte by sparse,
  low-rank, offset and shared-basis repairs, from calibration sums written by
  `cargo run --release -p tidal-cli --example overlay_calib_dump -- PACK calib.txt 4096 sx2.f32`.

Overlay names: `s8` 8 MB gate, `s64` 64 MB gate, `s64d` down, `s64m` ranked by weight error,
`s64r` random positions, `gain` gains only, `s8g` 8 MB gate + gains.
