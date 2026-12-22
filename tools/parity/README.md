# Parity checks

These scripts check that Tidal's forward pass matches Hugging Face transformers when both use
the same quantized expert weights. Run them after changing a kernel, the pack format or the
forward pass. They need Python 3 with PyTorch and transformers.

## Tiny random Qwen3-MoE (no download, about a minute)

One command runs the whole check and fails if the results drift:

```
cargo test --release -p tidal-cli --test parity -- --ignored
```

Set `TIDAL_PYTHON=/path/to/python` if `python3` is not the interpreter that has PyTorch. The test
writes a random checkpoint with `qwen3_tiny_make.py`, gets reference logits from
`qwen3_tiny_ref.py full|base`, packs the checkpoint with `tidal pack --dense bf16`, and compares
with `tidal logits` for exact 4-bit (`--mode full`) and base planes (`--mode base --prefill base`).
It expects the same top-1 token at 95% of positions or more and a last-position KL below 0.001.

The same test also checks a tiny random Mixtral (`mixtral_tiny.py make`, then `ref full|base`),
written in the Hugging Face hub layout (`block_sparse_moe.experts.E.w1/w2/w3`) that real Mixtral
checkpoints use.

## Small Mixtral checkpoints (run by hand)

`mixtral_ref.py` loads a whole Mixtral in f32, so use it for checkpoints that fit in RAM, such as
`axolotl-ai-co/tiny-mixtral-30m` or `Isotonic/TinyMixtral-4x248M-MoE`:

```
tidal pack --src MODEL_DIR --out PACK --dense bf16
python3 tools/parity/mixtral_ref.py MODEL_DIR --text "..." --mode full --out ref_full.json
tidal logits --pack PACK --text-in "..." --mode full --kv f32 --out eng_full.json
python3 tools/parity/compare.py ref_full.json eng_full.json
```

## OLMoE-1B-7B (real checkpoint, run by hand)

```
python3 tools/parity/reference.py OLMOE_DIR --ids 1,2,3,... --mode full --out ref_full.json
tidal pack --src OLMOE_DIR --out PACK --dense bf16
tidal logits --pack PACK --ids 1,2,3,... --mode full --kv f32 --out eng_full.json
python3 tools/parity/compare.py ref_full.json eng_full.json
```

Use `--mode base` on both sides (with `--prefill base` for `tidal logits`) for the base planes.
`reference.py` runs one layer at a time, so it fits in a laptop's RAM. The `out/` folder holds
earlier logits files; docs/RESULTS.md lists the measured agreement.

The CI suite (`cargo test --release --workspace`) does not need Python: its end-to-end tests
build tiny checkpoints in Rust (`crates/tidal-core/tests/common`).
