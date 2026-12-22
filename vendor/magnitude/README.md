# Code vendored from magnitude

Source: https://github.com/magnitudedev/magnitude, commit 653e41e1cad013acdb2c8e2bbb8d7c3c15e0ca58 (Dec 20 2026).
License: Apache-2.0 (copy in [LICENSE](LICENSE)). Copyright 2026 Magnitude AI Inc. (as stated in the license file).

| Directory | Upstream path | What Tidal uses it for |
|---|---|---|
| `seismic-io/` | `inference/seismic/io` | The SSD read engine for refinement planes: unbuffered reads (O_DIRECT on Linux with io_uring, FILE_FLAG_NO_BUFFERING with overlapped ReadFile on Windows, F_NOCACHE on macOS), coalescing, and a deadline-ordered queue where a blocking prefill fetch is "due" and a decode refinement is "read ahead". |
| `seismic-threads/` | `inference/seismic/threads` | Thread ownership that seismic-io's worker pool depends on. |
| `../clippy.toml` | `inference/clippy.toml` | Read by a seismic-threads unit test. |

Changes made here (the only ones):
- `Cargo.toml`: workspace-inherited fields replaced by literal values (version, edition, license, dependency versions); `[lints] workspace = true` removed.
- `seismic-io/tests/` removed (benchmarks that need magnitude's model files and hardware rig).

The rest of the source is unchanged. Upstream's unit tests (152) pass here.
