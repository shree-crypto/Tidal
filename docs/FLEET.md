# Fleet notes: deployment, remote experts, placement (simulated)

**Everything on this page is simulated or analytical, not measured.** It covers the parts of
running Tidal stages on many machines that are not built: copying a pack to many hosts, running
experts on another machine, and placing stage replicas so that one fault costs little. The
numbers come from `tools/stages/fleet_sim.py` (standard library only, fixed seeds). Its output
is in [results/stages/fleet-sim.json](results/stages/fleet-sim.json).

Inputs:
- Measured: the OLMoE-1B-7B pack (3.95 GB: base planes 2.01, refinement planes 1.61, dense
  0.33), one refinement record (1.5 MB), and the loopback results in [STAGES.md](STAGES.md): a
  93 ms decode gap in one process and 1.46 GB peak per stage.
- Assumed: 1 Gb Ethernet (125 MB/s each way), a 0.25 ms LAN round trip, 2 GB/s laptop NVMe for
  1.5 MB reads, hosts with 8, 16 or 32 GB, 10 racks of 20 hosts, and a fault that takes out a
  whole rack.

## 1. Getting a pack onto many hosts

Each host needs only its own stage's shard. The base planes, refinement planes and dense tensors
of a layer range are contiguous slices of `base.bin`, `low.bin` and `dense.bin`. The simulator
counts 64 MB pieces moving at 1 GbE, one piece per host link per tick. Pieces are checked by hash
on arrival. A host starts serving only once its whole shard is in (atomic activation), so no host
runs a half-copied model.

| hosts | one seed, whole pack to each | one seed, shard only (2 stages) | peer-assisted, shard only |
|---|---|---|---|
| 2 | 63 s | 32 s | 32 s |
| 4 | 127 s | 63 s | 32 s |
| 10 | 317 s | 158 s | 34 s |
| 25 | 792 s | 396 s | 38 s |

- **Shard-only copies halve the bytes.** That is already true of `stage-serve`, which reads only
  its shard.
- **Peer-assisted copying keeps the time almost flat** as hosts are added: every host that holds
  a piece uploads it to a host that lacks it, rarest piece first. This is BitTorrent's
  piece-exchange idea. Nothing here implements a
  torrent client or opens a port to the internet.
- **If built:** one trusted seed per site, pieces named by hash in a manifest signed with the
  stage key, peers limited to the same LAN, and an atomic switch to the new pack revision once
  all its pieces check out.
- **Not modelled:** shared rack uplinks, slow peers, or hosts joining mid-copy. Test 2 to 10
  real hosts before trusting the 25-host row.

## 2. Running experts on another machine

What it would cost per decode token to move expert work over the LAN instead of reading a
refinement from the local NVMe:

| option | cost |
|---|---|
| read one refinement from local NVMe | 0.79 ms |
| fetch one refinement over 1 GbE | 12.6 ms |
| every routed expert misses (16 layers × top-8 = 128 planes), fetched over 1 GbE | 1,611 ms per token |
| run the layer's remote experts there: one f16 activation out, the weighted sum back, one round trip per layer | 5.1 ms per token |
| measured decode gap, one process | 93 ms |

- **Fetching cold refinement planes over the network is about 16x slower than local NVMe.** It
  only makes sense off the critical path, for example while a session is paused for a tool call.
- **Sending activations to experts that live elsewhere is cheap in bytes,** about 5% of a token's
  time on a LAN. But it puts a round trip in every layer. A slow or lost peer then stalls every
  token, unless the local base plane stands in for its result.
- **A reasonable first design:** remote results only as optional improvements. If the answer is
  not back before the local base-plane result is ready, use the base plane. This is the same
  never-wait rule Tidal uses for the SSD. Not built.

## 3. Placing replicas so a fault costs little

A setup with 200 hosts in 10 racks gives about 1,000 two-stage OLMoE replicas, with 10% of the
stage slots kept as spares. One random rack fails, over 2,000 trials:

| placement | replicas | broken by the fault, to replay | after repair (mean) | worst case |
|---|---|---|---|---|
| each replica spans two racks, spares in every rack | 995 | 199 | 985 | 936 |
| both stages of a replica in one rack, spares in every rack | 992 | 99 | 987 | 963 |
| packed rack by rack, all spares in one rack | 993 | 101 | 988 | 965 |

- **Spreading one replica's stages across racks doubles the replicas a rack fault breaks.** It
  also lowers the worst case: every broken replica needs a replay, and the spare pool runs short.
- **Keeping a replica inside one fault domain** while spreading replicas and spares across
  domains works best. A single shared spare pool ties with it in this model, because one dead
  rack loses either some replicas or the spares, never both. Once spares sit in a slower rack, or
  behind the same rollout ring, the pooled design loses that tie.
- **Not modelled:** different CPU speeds, LAN contention between replicas, warm-up time of a
  spare (about 1.5 s to load a shard in the recovery drills), and correlated software faults.
  Real recovery times on wired hosts are the next measurement.
