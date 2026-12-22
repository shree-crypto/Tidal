# Contributing to Tidal

Thanks for helping. Tidal is licensed AGPL-3.0-only; by sending a change you agree that it is
licensed the same way.

## Before you send a change

- `cargo fmt --all` and `cargo test --release --workspace` pass (CI runs both on Linux and Windows,
  and again with `TIDAL_NO_SIMD=1` to test the portable kernels).
- A change to a kernel, the pack format or the forward pass keeps parity with the reference:
  `tools/parity/reference.py` (OLMoE, needs PyTorch + transformers) and
  `tools/parity/qwen3_tiny_*.py` (tiny random Qwen3-MoE, no download). Report the
  `compare.py` line before and after.
- A speed claim comes with the command, the machine and alternating runs against the baseline
  (`docs/RESULTS.md` shows the format). Label simulated numbers as simulated.
- Code under `vendor/` is upstream code. Change it only to fix a build or a bug, list the change in
  the README of that vendor directory, and keep its license header and LICENSE file.

## Layout

- `crates/tidal-core`: the library (formats, kernels, SSD store, KV cache, forward pass, scheduler).
- `crates/tidal-cli`: the `tidal` command.
- `vendor/`: third-party code, each directory with its LICENSE and a README naming the upstream
  source (see `NOTICE`).
- `tools/`: parity scripts, the Windows PC kit, the optional AWS runner.
- `docs/`: design and results.

## Reporting a security problem

See [SECURITY.md](SECURITY.md). Don't open a public issue for it.

## Reporting a bug

Open an issue with the command you ran, the `loaded ...` line tidal prints, your OS and CPU, and
the error. Never attach model weights.
