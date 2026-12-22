| mode | run | greedy tokens = one process | TTFT s | gap p50 ms | gap p95 ms | wire bytes/token | peak RSS GB (driver + stage) |
|---|---|---|---|---|---|---|---|
| full | one process | 32/32 | 1.30 | 151 | 167 | 0 | 2.67 |
| full | two stages, f32 | 32/32 | 1.30 | 122 | 166 | 8250 | 1.48 + 1.44 |
| full | two stages, f16 | 32/32 | 1.30 | 114 | 147 | 4154 | 1.48 + 1.44 |
| tidal | one process | 32/32 | 1.06 | 78 | 85 | 0 | 2.68 |
| tidal | two stages, f32 | 22/32 | 1.56 | 83 | 90 | 8250 | 1.47 + 1.44 |
| tidal | two stages, f16 | 22/32 | 1.40 | 82 | 88 | 4154 | 1.48 + 1.44 |
