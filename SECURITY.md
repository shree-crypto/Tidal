# Security policy

## Supported versions

Tidal is early (0.1.x). Only the latest release and `main` get security fixes.

## Reporting a vulnerability

Please don't open a public issue. Report it privately through GitHub: open the repository's
**Security** tab and choose **Report a vulnerability**. Include what you found, how to reproduce
it, and the version or commit.

We aim to reply within 7 days and to agree on a disclosure date with you once a fix is ready.

## What is in scope

- Crashes, memory-safety bugs or code execution from a crafted model file, pack file, tokenizer
  file or prompt (Tidal reads safetensors, GGUF and its own pack format).
- `unsafe` code and the C shims in `crates/tidal-core/csrc`.
- The optional accelerator and 3FS readers, which load shared libraries at run time.

Bugs in vendored code (`vendor/`) are welcome too; we pass them upstream.
