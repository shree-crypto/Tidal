#!/usr/bin/env bash
# Recovery drills on one machine over loopback (see docs/STAGES.md). Usage:
#   tools/stages/recovery.sh PACK OUT_DIR [SPLIT] [N]
# A: the stage process dies mid-decode; a spare process on another port takes over (replay).
# B: the stage process dies; a supervisor restarts it on the same port; it restores its
#    checkpoint, so only the tail is replayed.
# C: the driver is killed mid-decode (SIGKILL) and restarted from its journal; mock tool
#    actions must not repeat.
# Needs OUT_DIR/one-full.json from loopback.sh (the one-process reference) for token checks.
set -euo pipefail
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
PACK=$1; OUT=$2; SPLIT=${3:-8}; N=${4:-32}
BIN=${BIN:-target/release/tidal}
L=$(python3 -c "import json;print(json.load(open('$PACK/tidal.json'))['config']['layers'])")
mkdir -p "$OUT"
PROMPT="The history of the Darjeeling Himalayan Railway begins in 1879, when"
STAGE=(--pack "$PACK" --layers "$SPLIT:$L" --mode full --kv f32 --cache-mb 256)
DRV=(--pack "$PACK" --layers "0:$SPLIT" --prompt "$PROMPT" --n "$N" --mode full --kv f32 --cache-mb 256)
wait_listen() { for _ in $(seq 150); do grep -q "listening" "$1" 2>/dev/null && return; sleep 0.2; done; }

# A: replacement
"$BIN" stage-serve "${STAGE[@]}" --listen 127.0.0.1:7071 --fail-after 20 2> "$OUT/A-primary.log" & P1=$!
"$BIN" stage-serve "${STAGE[@]}" --listen 127.0.0.1:7072 2> "$OUT/A-spare.log" & P2=$!
wait_listen "$OUT/A-primary.log"; wait_listen "$OUT/A-spare.log"
"$BIN" stage-run "${DRV[@]}" --stages "127.0.0.1:7071|127.0.0.1:7072" --out "$OUT/A.json" \
  > "$OUT/A.txt" 2> "$OUT/A.log"
kill $P1 $P2 2>/dev/null || true; wait 2>/dev/null || true

# B: restart with checkpoint
CK=$(mktemp -d)
( "$BIN" stage-serve "${STAGE[@]}" --listen 127.0.0.1:7071 --ckpt-dir "$CK" --fail-after 20 \
    2> "$OUT/B-stage1.log" || true
  "$BIN" stage-serve "${STAGE[@]}" --listen 127.0.0.1:7071 --ckpt-dir "$CK" 2> "$OUT/B-stage2.log" ) &
SUP=$!
wait_listen "$OUT/B-stage1.log"
"$BIN" stage-run "${DRV[@]}" --stages 127.0.0.1:7071 --ckpt-every 8 --out "$OUT/B.json" \
  > "$OUT/B.txt" 2> "$OUT/B.log"
pkill -f "ckpt-dir $CK" 2>/dev/null || true; wait $SUP 2>/dev/null || true; rm -rf "$CK"

# C: driver crash and resume from the journal
J="$OUT/C.journal"; T="$OUT/C-tools.log"; rm -f "$J" "$T"
"$BIN" stage-serve "${STAGE[@]}" --listen 127.0.0.1:7071 2> "$OUT/C-stage.log" & P1=$!
wait_listen "$OUT/C-stage.log"
timeout -s KILL 4 "$BIN" stage-run "${DRV[@]}" --stages 127.0.0.1:7071 --journal "$J" \
  --tool-every 4 --tool-log "$T" --out "$OUT/C-first.json" > /dev/null 2> "$OUT/C-first.log" || true
echo "killed driver after $(grep -c '^tok' "$J") journaled tokens, $(wc -l < "$T") tool actions" | tee "$OUT/C-kill.txt"
"$BIN" stage-run "${DRV[@]}" --stages 127.0.0.1:7071 --journal "$J" \
  --tool-every 4 --tool-log "$T" --out "$OUT/C.json" > "$OUT/C.txt" 2> "$OUT/C.log"
kill $P1 2>/dev/null || true; wait 2>/dev/null || true

python3 - "$OUT" <<'PY'
import json, sys, collections
d = sys.argv[1]
ref = json.load(open(f"{d}/one-full.json"))["tokens"]
lines = ["| drill | greedy tokens = one process | reconnects | positions replayed | recovery s | checkpoints |", "|---|---|---|---|---|---|"]
for k, name in [("A", "stage lost, spare takes over"), ("B", "stage restarted, checkpoint restored"), ("C", "driver killed, resumed from journal")]:
    r = json.load(open(f"{d}/{k}.json"))
    agree = sum(a == b for a, b in zip(r["tokens"], ref))
    lines.append(f"| {name} | {agree}/{len(ref)} | {r['reconnects']} | {r['replayed_positions']} | {r['recovery_s']:.2f} | {r['checkpoints']} |")
ids = [l.split()[1] for l in open(f"{d}/C-tools.log")]
dup = [i for i, c in collections.Counter(ids).items() if c > 1]
lines.append("")
lines.append(f"Drill C: {len(ids)} mock tool actions in the log, {len(dup)} duplicated.")
open(f"{d}/recovery.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
PY
