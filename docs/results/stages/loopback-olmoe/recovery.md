| drill | greedy tokens = one process | reconnects | positions replayed | recovery s | checkpoints |
|---|---|---|---|---|---|
| stage lost, spare takes over | 32/32 | 1 | 34 | 1.72 | 0 |
| stage restarted, checkpoint restored | 32/32 | 1 | 1 | 1.72 | 4 |
| driver killed, resumed from journal | 32/32 | 0 | 1 | 0.75 | 0 |

Drill C: 8 mock tool actions in the log, 0 duplicated.
