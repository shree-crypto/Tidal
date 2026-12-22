#!/usr/bin/env bash
# Two-stage parity and latency on one machine over loopback (see docs/STAGES.md).
# Usage: tools/stages/loopback.sh PACK OUT_DIR [SPLIT] [N]
# Runs: one process (reference), then layers 0:SPLIT in the driver and SPLIT:L in a stage
# process, for --wire f32 and f16, in --mode full (deterministic) and --mode tidal.
set -euo pipefail
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
PACK=$1; OUT=$2; SPLIT=${3:-8}; N=${4:-32}
BIN=${BIN:-target/release/tidal}
L=$(python3 -c "import json;print(json.load(open('$PACK/tidal.json'))['config']['layers'])")
mkdir -p "$OUT"
PROMPT="The history of the Darjeeling Himalayan Railway begins in 1879, when"
COMMON=(--pack "$PACK" --prompt "$PROMPT" --n "$N" --kv f32 --cache-mb 256)
for MODE in full tidal; do
  "$BIN" stage-run "${COMMON[@]}" --mode "$MODE" --out "$OUT/one-$MODE.json" \
    > "$OUT/one-$MODE.txt" 2> "$OUT/one-$MODE.log"
  for WIRE in f32 f16; do
    "$BIN" stage-serve --pack "$PACK" --layers "$SPLIT:$L" --listen 127.0.0.1:7071 \
      --mode "$MODE" --kv f32 --cache-mb 256 2> "$OUT/stage-$MODE-$WIRE.log" &
    SP=$!
    for _ in $(seq 100); do grep -q listening "$OUT/stage-$MODE-$WIRE.log" && break; sleep 0.2; done
    "$BIN" stage-run "${COMMON[@]}" --mode "$MODE" --layers "0:$SPLIT" --stages 127.0.0.1:7071 \
      --wire "$WIRE" --out "$OUT/two-$MODE-$WIRE.json" \
      > "$OUT/two-$MODE-$WIRE.txt" 2> "$OUT/two-$MODE-$WIRE.log"
    kill $SP; wait $SP 2>/dev/null || true
  done
done
python3 - "$OUT" <<'PY'
import json, sys, os
d = sys.argv[1]
rows = []
for mode in ["full", "tidal"]:
    ref = json.load(open(f"{d}/one-{mode}.json"))
    def row(name, r):
        agree = sum(a == b for a, b in zip(r["tokens"], ref["tokens"]))
        rss = [r["driver_peak_rss_bytes"]] + r["remote_peak_rss_bytes"]
        return f"| {mode} | {name} | {agree}/{len(ref['tokens'])} | {r['ttft_s']:.2f} | {r['gap_ms_p50']:.0f} | {r['gap_ms_p95']:.0f} | {r['wire_bytes']/max(1,r['prompt_tokens']+len(r['tokens'])):.0f} | {' + '.join(f'{x/1e9:.2f}' for x in rss)} |"
    rows.append(row("one process", ref))
    for w in ["f32", "f16"]:
        rows.append(row(f"two stages, {w}", json.load(open(f"{d}/two-{mode}-{w}.json"))))
hdr = "| mode | run | greedy tokens = one process | TTFT s | gap p50 ms | gap p95 ms | wire bytes/token | peak RSS GB (driver + stage) |\n|---|---|---|---|---|---|---|---|"
open(f"{d}/summary.md", "w").write(hdr + "\n" + "\n".join(rows) + "\n")
print(hdr); print("\n".join(rows))
PY
