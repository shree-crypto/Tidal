# Pipeline stages: one model across processes or machines

`tidal stage-serve` and `tidal stage-run` split a model into contiguous layer ranges. Each range
runs in its own process, on one machine or on several machines on a wired network. Each process
keeps the KV cache of its own layers, and only the hidden state crosses a stage boundary: 8 KB
per token for OLMoE in f32, 4 KB in f16.

Tested on one machine over loopback only. Two-machine runs are untested: the steps are
[below](#running-on-two-wired-machines).

## Prior work this builds on

- **Petals** (Borzunov et al., ACL 2023 demo; NeurIPS 2023). Servers hold contiguous blocks and
  their attention caches, and only activations travel. The client keeps the inputs it sent to
  each server, so it can replay them to a replacement server when one fails. Tidal's driver
  log and replay are this design. No Petals code is used.
- **Pipeline parallelism** (GPipe, Huang et al. 2019; PipeDream, Narayanan et al. 2019) and
  inference splitters such as llama.cpp's RPC backend, exo and distributed-llama all split
  layers across devices. Tidal adds no new splitting scheme.

What Tidal adds on top:

- Shard-only loading. A stage reads only its layers' dense tensors and base planes, plus the
  embeddings on the first stage and the head on the last. Every stage keeps its own SSD
  refinement cache and per-token budget.
- Steps addressed by position. Every step carries the session position it starts at. If the
  reply to a step is lost, the stage answers the retry from memory instead of running it twice.
  A step that starts earlier than the cache end cuts the cache back first. A step that would
  leave a gap is refused.
- Checkpoints. A stage writes its session's KV and tokens to disk on request, under temporary
  names that are then renamed. A restarted stage restores them, so the driver replays only the
  positions after the last checkpoint.
- Ownership epochs. A driver restarted from its journal opens the session with a higher epoch.
  Stages then refuse the old driver, if it is still alive.
- An at-most-once action journal. The driver journals each committed token and each tool
  action, as an intent before it runs and as done after. After a crash, an action with an
  intent is never started again. If it had no "done" record, it is reported as unknown.

## Commands

```bash
# stage process: layers 8..16, loopback only (the default)
tidal stage-serve --pack PACK --layers 8:16 --listen 127.0.0.1:7071 [--ckpt-dir DIR] [run options]

# driver: embeddings + layers 0..8 here, then the stage; a spare after |, more stages after ,
tidal stage-run --pack PACK --layers 0:8 --stages 127.0.0.1:7071|127.0.0.1:7072 \
    --prompt "..." --n 64 [--wire f32|f16] [--ckpt-every 16] [--journal run.journal] \
    [--tool-every 4 --tool-log tools.log] [--replay steps|batch] [--out report.json]
```

- `--wire f32` (default) gives stage outputs bit-identical to one process. `f16` halves the
  traffic.
- `--replay steps` (default) resends each lost step exactly as it was first sent. In `base` and
  `full` precision this rebuilds the same KV. `batch` resends the missing positions as one
  prefill, which is faster but rebuilds decode positions at prefill precision.
- `--journal FILE` makes the driver restartable. Run the same command again after a crash and it
  resumes: it recomputes its own layers from the journaled tokens and sends each stage only what
  it lacks.
- `--tool-every N --tool-log FILE` is a mock tool. Every N generated tokens, it appends a line to
  the log, at most once.
- Every stage uses its own `--cache-mb` and `--budget-mb`, so two stages read up to twice as
  much per token as one process. To match one process, halve both.
- Not supported in stage mode yet: the GPU backend (refused), `--prefill tail:N` (ignored), and
  the multi-agent bench. A stage runs one step at a time.

## Results (December 22, one machine, loopback)

OLMoE-1B-7B (16 layers, 64 experts, top-8), packed with `--dense q4k`. 4-vCPU Xeon VM, 15 GB
RAM. The split is layers 0..8 in the driver and 8..16 in a stage process. f32 KV, 256 MB
refinement cache per process, 32 generated tokens. Raw outputs, logs and journals are in
[results/stages/loopback-olmoe](results/stages/loopback-olmoe). They come from
`tools/stages/loopback.sh` and `tools/stages/recovery.sh`.

| mode | run | greedy tokens = one process | TTFT s | gap p50 ms | gap p95 ms | wire bytes/token | peak RSS GB (driver + stage) |
|---|---|---|---|---|---|---|---|
| full | one process | 32/32 | 1.30 | 151 | 167 | 0 | 2.67 |
| full | two stages, f32 | 32/32 | 1.30 | 122 | 166 | 8250 | 1.48 + 1.44 |
| full | two stages, f16 | 32/32 | 1.30 | 114 | 147 | 4154 | 1.48 + 1.44 |
| tidal | one process | 32/32 | 1.06 | 78 | 85 | 0 | 2.68 |
| tidal | two stages, f32 | 22/32 | 1.56 | 83 | 90 | 8250 | 1.47 + 1.44 |
| tidal | two stages, f16 | 22/32 | 1.40 | 82 | 88 | 4154 | 1.48 + 1.44 |

- **Memory.** Each process holds about 55% of the one-process peak, so a model that does not fit
  in one machine's RAM fits in two.
- **Exact precision (`full`).** Two stages give the same greedy tokens as one process at both
  wire widths. On tiny test models the f32 logits are bit-identical
  (`crates/tidal-core/tests/stage.rs`).
- **Tidal precision.** Two stages diverge from one process after 22 tokens. One-process Tidal
  runs are repeatable (three runs, 32/32), so the split itself changes the output. The likely
  causes: each stage has its own refinement cache and budget, and lookahead cannot predict across
  the stage boundary. With both cache and budget halved per stage, the agreement is still 22/32.
  The text differs; whether its quality changes was not measured.
- **Latency.** Over loopback, time per token is the same as one process within run-to-run noise
  on this VM (single runs, ±20%; the exact-mode split was not really faster). TTFT is up to 0.5 s
  longer in Tidal mode. Loopback has no network delay. On 1 Gb Ethernet, 8 KB per token is
  about 0.07 ms on the wire plus the round trip. That is an estimate, not measured.

Recovery drills (`full` precision, `--replay steps`):

| drill | greedy tokens = one process | reconnects | positions replayed | recovery s | checkpoints |
|---|---|---|---|---|---|
| stage process dies mid-decode, a spare process takes over | 32/32 | 1 | 34 | 1.72 | 0 |
| stage process dies, restarted on the same port, restores its checkpoint (`--ckpt-every 8`) | 32/32 | 1 | 1 | 1.72 | 4 |
| driver killed with SIGKILL mid-decode, rerun from its journal | 32/32 | 0 | 1 | 0.75 | 0 |

- In the driver drill, 8 mock tool actions ran and none was repeated.
- Recovery time includes waiting for the spare or the restarted process to answer. The restarted
  process loads its shard in about 1.5 s.

## Running on two wired machines

You need two machines with the same pack (copy the directory; the driver checks a fingerprint of
`tidal.json`) and a wired link between them. Below, machine A runs the driver, and machine B
runs the stage at 192.168.1.20.

1. **Pick the split.** Each side holds about its share of layers in RAM. For OLMoE, about
   0.13 GB per layer of base planes plus dense weights. Put more layers on the machine with more
   free memory, for example `0:10` on A and `10:16` on B.
2. **Choose how to connect.** Use one of these:
   - **SSH tunnel (encrypted, no open port).** Keep the stage on 127.0.0.1. On A, run
     `ssh -N -L 7071:127.0.0.1:7071 user@192.168.1.20` and use `--stages 127.0.0.1:7071`.
   - **Shared key on the LAN.** Make a key once and copy the file to both machines:
     `python3 -c "import secrets;print(secrets.token_hex(32))" > tidal.key`. The key proves both
     sides to each other (HMAC-SHA256), but traffic is not encrypted. Use this only on a network
     you trust. Without `--key-file`, a stage refuses to listen on anything but loopback.
3. **On B, start the stage:**
   ```bash
   tidal stage-serve --pack PACK --layers 10:16 --listen 192.168.1.20:7071 --key-file tidal.key \
       --ckpt-dir ~/tidal-ckpt --kv q4
   ```
   On Windows, allow `tidal.exe` through the firewall for private networks only, when asked.
4. **On A, run the driver** with the same model options:
   ```bash
   tidal stage-run --pack PACK --layers 0:10 --stages 192.168.1.20:7071 --key-file tidal.key \
       --kv q4 --prompt "..." --n 64 --ckpt-every 16 --journal run.journal --out two-host.json
   ```
5. **For the baseline**, run the same `stage-run` on A without `--layers` and `--stages`.
6. **To test recovery,** stop the stage on B mid-run (Ctrl+C) and start it again within 30
   seconds (`--recover-secs`). The driver reconnects, the stage restores its checkpoint, and the
   run continues.

The report JSON has TTFT, every inter-token gap, wire bytes, and each process's peak memory. Peak
memory is read on Linux only: it shows 0 on Windows, so use Task Manager there.

## Limits

- Replay sends hidden states the driver logged. The driver's log grows by one hidden vector per
  position per remote stage (8 KB per token for OLMoE in f32).
- If a stage is lost with no checkpoint and no spare, the run waits up to `--recover-secs`, then
  stops. The journal still allows a later resume.
- The driver runs stages one after another for each step. Pipelining several sessions across
  stages is not built.
- Peer-assisted deployment, remote expert execution and fleet placement are not built. Their
  simulations and design notes are in [FLEET.md](FLEET.md).
