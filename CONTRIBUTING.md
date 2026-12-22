# Contributing to Tidal

Thanks for helping. Tidal is licensed AGPL-3.0-only; by sending a change you agree that it is
licensed the same way. Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md).

The most useful contribution right now is a measurement on your own machine: run
[tools/laptop-kit](tools/laptop-kit) (Windows) or the commands in [docs/RESULTS.md](docs/RESULTS.md)
and open an issue with the output.

## Building and testing

See "Building from source" in the [README](README.md). Before you send a change:

```sh
cargo fmt --all
cargo build --release --workspace
cargo test --release --workspace -- --test-threads=2
TIDAL_NO_SIMD=1 cargo test --release --workspace -- --test-threads=2   # portable kernels
cargo clippy --release --workspace                                     # advisory
```

CI runs the same steps on Linux and Windows, and on Linux also builds `--features pjrt,hf3fs`.
CI skips three vendored seismic-io tests that depend on the disk of the machine running them
(the list is in `.github/workflows/ci.yml`); if they fail locally on a cloud or virtual disk, that
is expected.

After a merge, `main` also gets a CodeQL security scan, a test coverage report and an OpenSSF
Scorecard check of the workflows; CodeQL and Scorecard run weekly too. None of them blocks a pull
request, and all three leave `vendor/` out where they can.

## Changes to kernels, the pack format or the forward pass

Keep parity with the reference and report the `compare.py` line before and after:

- OLMoE (needs PyTorch, transformers and the checkpoint):

  ```sh
  python3 tools/parity/reference.py OLMoE-1B-7B-0924 --ids 1,2,3 --mode full --out ref_full.json
  tidal pack --src OLMoE-1B-7B-0924 --out olmoe-bf16 --dense bf16
  tidal logits --pack olmoe-bf16 --ids 1,2,3 --mode full --kv f32 --out eng_full.json
  python3 tools/parity/compare.py eng_full.json ref_full.json
  ```

  For the base planes use `--mode base` in both, plus `--prefill base` for `tidal logits`.
- Tiny random Qwen3-MoE (no download, needs PyTorch and transformers): one command runs the whole
  check and fails if the results drift:
  `cargo test --release -p tidal-cli --test parity -- --ignored`.

[tools/parity/README.md](tools/parity/README.md) has the details.

Current results are in [docs/results/parity.txt](docs/results/parity.txt).

## Speed and quality claims

- Give the command, the machine and alternating runs against the baseline; report medians
  ([docs/RESULTS.md](docs/RESULTS.md) shows the format).
- Commit the raw output to `docs/results/` and say in `docs/results/README.md` which table it backs.
  A number in the docs without a raw file must say so.
- Label simulated or estimated numbers as such, and label code paths that have not run on the
  hardware they target as untested.

## Documentation

- Public items in `tidal-core` have `///` docs; keep it that way for anything you add. Check with
  `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p tidal-core`.
- The `tidal help` text is the `//!` block at the top of `crates/tidal-cli/src/main.rs`; update it
  when you add or change an option.

## Vendored code

Code under `vendor/` is upstream code under its own license. Change it only to fix a build or a
bug, list the change in the README of that vendor directory, and keep its license header and
LICENSE file.

## Layout

- `crates/tidal-core`: the library (formats, kernels, SSD store, KV cache, forward pass, scheduler).
- `crates/tidal-cli`: the `tidal` command.
- `vendor/`: third-party code, each directory with its LICENSE and a README naming the upstream
  source (see [NOTICE](NOTICE)).
- `tools/`: parity scripts and the Windows PC kit.
- `docs/`: design, hardware notes and results.

## Reporting a security problem

See [SECURITY.md](SECURITY.md). Don't open a public issue for it.

## Reporting a bug

Open an issue with the command you ran, the `loaded ...` line tidal prints, your OS and CPU, and
the error. Never attach model weights.
