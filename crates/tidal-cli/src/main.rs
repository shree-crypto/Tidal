// SPDX-License-Identifier: AGPL-3.0-only
//! tidal: command-line front end.
//!
//!   tidal pack   --src HF_DIR --out PACK_DIR [--dense bf16|q8|q4|q4k|q8_0|q6k]  (q4k/q8_0/q6k use llama.cpp ggml kernels)
//!                [--quant rtn|search] [--alpha 0.5]  (search: lower error for 4-bit and 2-bit base together)
//!                [--bundles 16 --channel-order ORDER.bin]  (channel bundles: refinement readable in parts)
//!   tidal bundle-order --pack DIR --text FILE --out ORDER.bin [--seqs 8] [--seq-len 128] [--per-expert 24]
//!                (rank each expert's channels by refinement error on real text, for pack --channel-order)
//!   tidal run    --pack DIR --prompt TEXT [--n 64] [run options]
//!   tidal ppl    --pack DIR --text FILE [--ctx 512] [--prefix 64] [--max-tokens N] [run options]
//!   tidal pass-cost --pack DIR [--ns 1,2,3,4,5,8] [--reps 5] [--prompt-len 64] [run options]
//!   tidal logits --pack DIR --ids 1,2,3 | --text-in TEXT  --out FILE.json  [--stepwise on] [run options]
//!   tidal bench  --pack DIR [--agents 4] [--tokens 64] [--pause-every 16] [--pause-len 8] [--lending on|off] [--batch on|off] [run options]
//!                [--shared-prefix on] [--prefix-cache on] [--prefix-blocks N]  (agents share a system prompt; reuse its KV blocks)
//!                [--ctx 4096] [--reserve-mb 300] [--guard 0.25] [--spill-dir DIR] [--outs FILE.json] [--show on]
//!                [--warm on]  (read every refinement that fits before the clock starts, as llama-bench's warmup run does)
//!                [--lend-min-pause N]  (lend only pauses predicted to last N+ steps; 0: always lend)
//!                [--spill incremental|full]  (incremental: a pause writes only the KV added since the last one)
//!                [--kv-account reserve|used]  (used: charge each agent its KV pages, not --ctx; the cache
//!                                             gets the rest and shrinks as sessions grow)
//!                [--priority on] [--fg-share 0.75]  (agent 0 is waited on and gets that share of the budget)
//!                [--tool-tokens N]  (on resume, prefill N tokens of tool output before decoding)
//!                [--restore on] [--restore-slots 256] [--restore-lead 2] [--restore-protect 64]
//!                [--power-aware on] [--power-every 32] [--priority-floor 0.5]  (starvation cap)
//!                [--pause-jitter J] [--pause-sync on] [--kv-lead L]  (missed and overlapping returns; deadline-aware KV restore)
//!                --ctx must cover the prompt and generated tokens of each agent.
//!                decode_tok_s times model calls. decode_wall_tok_s includes scheduling and KV spill/restore.
//!                Expert read totals include background reads completed during the phase's reported drain time.
//!   tidal serve  --pack DIR [--port 8080] [--slots 4] [--queue 16] [--ctx 4096] [--max-tokens 512]
//!                [--deadline-s 600] [--mem-gb G] [--lending on|off] [run options]
//!                [--chat-template FILE] [--alias NAME] [--trim-to 0.6] [--ahead on|off]
//!                local HTTP server: GET /health, POST /completion (llama.cpp format),
//!                POST /v1/chat/completions, GET /v1/models (OpenAI format); see docs/SERVER.md
//!   tidal tasks  --pack DIR --tasks FILE.jsonl --prompt-file FILE --out FILE.jsonl [--max-tokens 64]
//!                [--pod 0.5,0.8] [--limit N]  (tool-call tasks: 2-bit, 4-bit, selective escalation and
//!                per-step escalation on uncertainty; score with tools/tasks/score.py)
//!   tidal gen    --pack DIR --prompts FILE.jsonl --out FILE.jsonl [--prefix-cache on] [run options]
//!                (greedy completions of {id, prompt, max_tokens, stop} lines, with timings)
//!   tidal power  [--battery-scale 0.5] [--ssd-temp-soft 65] [--ssd-temp-hard 75]  (what --power-aware sees)
//!   tidal stage-serve --pack DIR --layers FIRST:END [--listen 127.0.0.1:7070] [--key-file FILE]
//!                [--ckpt-dir DIR] [--fail-after N] [run options]   (one pipeline stage; a
//!                non-loopback --listen needs --key-file; see docs/STAGES.md)
//!   tidal stage-run --pack DIR --layers 0:K --stages HOST:PORT[|SPARE:PORT][,NEXT...] --prompt TEXT
//!                | --ids 1,2,3 [--n 64] [--wire f32|f16] [--replay steps|batch] [--ckpt-every N]
//!                [--journal FILE] [--tool-every N --tool-log FILE] [--recover-secs 30]
//!                [--logits on] [--out FILE.json] [--key-file FILE] [run options]
//!   tidal info   --pack DIR
//!   tidal profile --pack DIR [--samples 10]   (writes DIR/profile.bin: per-expert error scores)
//!   tidal devices --pjrt PLUGIN.so   (TPU: libtpu.so; Trainium/Inferentia: Neuron PJRT plugin)
//!   tidal devices --gpu              (GPUs that --gpu on can use; builds with a GPU feature)
//!   tidal npu [--pack DIR] [--emulate]  (short check of the NPU: right answers? how fast? With
//!                a pack also prompts with and without it. Builds with --features npu, Windows)
//!   tidal version                    (also --version; which build this is)
//!
//! run options:
//!   --mode tidal|base|full     decode precision (default tidal)
//!   --prefill full|decode|tail:N  full: exact 4-bit, waits on the SSD (default); decode: same rule
//!                              as --mode, so tidal prefill never waits ("base" is an alias);
//!                              tail:N: decode rule for all but the last N tokens, exact for those
//!   --forecast-slots 0         after a prefill, keep its N heaviest refinements resident (and
//!                              fetch evicted ones) for --forecast-tokens 64 engine tokens
//!   --floor-mb 0               pin the most sensitive refinements in RAM (needs --floor-calib
//!                              FILE; --floor-score energy|mass; --floor-calib-tokens 2048)
//!   --budget-mb 25             SSD MB that may be queued per decode token (tidal)
//!   --wait-us 2000             longest wait per layer for refinements being read, after the
//!                              layer's other experts ran (tidal decode; 0: never wait)
//!   --refine-top 2             refinement candidates per token per layer (tidal)
//!   --bundles K                bundle packs only: extend a missing refinement K channel bundles
//!                              per read and run experts on the bundles that have arrived (tidal);
//!                              0 reads whole records (default)
//!   --lookahead on|off         queue next-layer refinements early (default on)
//!   --full-ahead on|off        also in exact (full) decode (default off, or TIDAL_FULL_AHEAD=1)
//!   --max-experts N            decode with only the N experts each token's router weighs most
//!                              (default 0: all it picks); faster, less exact, not with --gpu-graph
//!   --prefill-ahead on|off     exact prefill: read the next layer's experts while a layer computes
//!                              (default on; the result is the same)
//!   --refine-rank profile|gate rank candidates by gate^2 x profile error score (default) or by
//!                              gate weight; packs without profile.bin always rank by gate
//!   --rate-reservoir R         rate control: unspent decode budget carries over (up to R tokens'
//!                              worth) and a read is queued only if its value reaches a price that
//!                              keeps the average spend at --budget-mb (0 = off; 3 measured best)
//!   --rate-eta E               step size of that price (default 0.2)
//!   --use-resident on|off      also refine non-candidates whose planes are in RAM (default on)
//!   --cache-policy lru|mass|freq  keep refinements by recency (default), decayed gate mass, or
//!                              decayed use frequency with an admission screen (no read for an
//!                              expert colder than every cached one)
//!   --half-life H              mass: tokens (default 1024); freq: forward passes (default 16)
//!   --prefetch-hot on|off      mass/freq policy: spend leftover budget on hot experts (default on)
//!   --kv k8v4|q4|f32           KV cache format (default k8v4: 8-bit keys, 4-bit values)
//!   --cache-mb N               refinement cache size for run/ppl/logits (default 1024)
//!   --mem-gb G                 bench: engine RAM budget; cache = budget - dense - base - KV - reserve
//!   --base ram|ssd             where the 2-bit base planes live. ssd: for models too big for RAM;
//!                              the OS keeps the experts in use in free RAM and reads the rest
//!                              when needed, outside --budget-mb and --mem-gb. The first run
//!                              writes base.panels.bin into the pack (as large as base.bin, which
//!                              is then needed only by --base ram). CPU only
//!   --draft 0                  run/gen/serve: most tokens guessed ahead per pass, looked up in the
//!                              text so far; same text, fewer passes, off by itself when it
//!                              does not pay (0: never guess)
//!   --readers 4                SSD reader threads
//!   --direct on|off            unbuffered SSD reads (default on)
//!   --threads N                compute threads (default: all cores)
//!   --pjrt PLUGIN.so           run dense matmuls on a PJRT accelerator (builds with --features pjrt)
//!   --gpu on|off               run experts on the GPU (builds with --features vulkan or cuda:
//!                              llama.cpp's ggml GPU code; or --features gpu: Tidal's wgpu shaders)
//!   --gpu-backend auto|ggml|wgpu  which GPU code to use when both are built (auto: ggml)
//!   --gpu-slots 128            experts kept on the GPU. ggml: converted experts, at least one
//!                              layer's worth (OLMoE: 3.9 MB each); wgpu: refinement planes
//!                              (1.5 MB each), base planes always on the GPU
//!   --gpu-share 1.0            share of expert work sent to the GPU; the CPU runs the rest at the
//!                              same time (0.5: the busiest experts on the GPU, the others on the CPU)
//!   --gpu-graph on|off         the whole forward pass on the GPU as one llama.cpp ggml graph per
//!                              batch (builds with --features vulkan or cuda). Every expert sits
//!                              on the GPU at 4 bits, refined in place as Tidal reads refinement
//!                              planes; needs GPU memory for the dense weights, all experts at
//!                              4 bits and the KV cache. KV lives on the GPU: prefix sharing and
//!                              KV spill/restore are off. On by itself for models that run only
//!                              on the GPU
//!   --gpu-ctx 4096             KV positions per session on the GPU (--gpu-graph)
//!   --gpu-sessions 1           sessions whose KV the GPU keeps at once; others are replayed
//!   --gpu-experts 0            experts per layer the GPU holds (0: all), for models that do not fit:
//!                              the GPU runs attention and the experts it holds, the CPU the others
//!                              (from RAM, or the SSD with --base ssd); the most used move to the GPU.
//!                              A model that runs only on the GPU gets a quarter with --base ssd
//!   --npu on|off|emulate       read prompts with the NPU: the busiest experts of each layer run
//!                              there, the others on the CPU at the same time (AMD Ryzen AI chips
//!                              with an XDNA 2 NPU, Windows, builds with --features npu). emulate:
//!                              the NPU's arithmetic on the CPU, slow, for testing
//!   --npu-gb 4.5               RAM for the experts the NPU keeps in its own 4-bit format, besides
//!                              the CPU's (all of OLMoE's: 4.1 GB)

// the large serde_json::json! reports below need more macro recursion than the default 128
#![recursion_limit = "512"]

mod http;
#[cfg(feature = "npu")]
mod npu;
mod server;
mod stage;

use tidal_core::{bundles, kv, model, pack, profile, quant, sched};

mod tasks;

use anyhow::{bail, Context, Result};
use kv::KvMode;
use model::{argmax, logprob, Model, Precision, RefineRank, RunOpts};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;
use tidal_core::spec::Guesser;

/// `tidal CMD --key value ...`; a flag with no value (or followed by another flag) reads as "on".
struct Args {
    cmd: String,
    kv: HashMap<String, String>,
}

impl Args {
    fn parse() -> Result<Self> {
        let mut it = std::env::args().skip(1);
        let cmd = it.next().unwrap_or_else(|| "help".into());
        let mut kv = HashMap::new();
        let rest: Vec<String> = it.collect();
        let mut i = 0;
        while i < rest.len() {
            let k = rest[i].trim_start_matches('-').to_string();
            if i + 1 < rest.len() && !rest[i + 1].starts_with("--") {
                kv.insert(k, rest[i + 1].clone());
                i += 2;
            } else {
                kv.insert(k, "on".into());
                i += 1;
            }
        }
        Ok(Self { cmd, kv })
    }
    fn get(&self, k: &str) -> Option<&str> {
        self.kv.get(k).map(|s| s.as_str())
    }
    fn s(&self, k: &str, d: &str) -> String {
        self.get(k).unwrap_or(d).to_string()
    }
    fn n<T: std::str::FromStr>(&self, k: &str, d: T) -> Result<T> {
        match self.get(k) {
            Some(v) => v
                .parse()
                .map_err(|_| anyhow::anyhow!("--{k}: cannot parse {v:?}")),
            None => Ok(d),
        }
    }
    fn on(&self, k: &str, d: bool) -> bool {
        match self.get(k) {
            Some("on") | Some("true") | Some("1") | Some("yes") => true,
            Some("off") | Some("false") | Some("0") | Some("no") => false,
            _ => d,
        }
    }
    fn req(&self, k: &str) -> Result<String> {
        self.get(k)
            .map(|s| s.to_string())
            .with_context(|| format!("missing --{k}"))
    }
}

fn run_opts(a: &Args) -> Result<RunOpts> {
    let decode =
        Precision::parse(&a.s("mode", "tidal")).context("--mode must be tidal, base or full")?;
    let pf = a.s("prefill", "full");
    let (prefill_full, prefill_tail) = match pf.as_str() {
        "full" => (true, 0),
        "decode" | "base" => (false, 0),
        o => match o
            .strip_prefix("tail:")
            .and_then(|n| n.parse::<usize>().ok())
        {
            Some(n) if n >= 2 => (true, n),
            _ => bail!("--prefill {o}: use full, decode or tail:N (N >= 2)"),
        },
    };
    Ok(RunOpts {
        decode,
        prefill_full,
        refine_top: a.n("refine-top", 2usize)?,
        budget_bytes: (a.n("budget-mb", 25.0f64)? * 1e6) as usize,
        wait_us: a.n("wait-us", 2000u64)?,
        lookahead: a.on("lookahead", true),
        full_ahead: a.on(
            "full-ahead",
            std::env::var("TIDAL_FULL_AHEAD").as_deref() == Ok("1"),
        ),
        prefill_ahead: a.on("prefill-ahead", true),
        prefetch_hot: a.on("prefetch-hot", true),
        refine_rank: RefineRank::parse(&a.s("refine-rank", "profile"))
            .context("--refine-rank must be gate or profile")?,
        use_resident: a.on("use-resident", true),
        priority: Vec::new(),
        priority_floor: a.n("priority-floor", 0.0f32)?,
        forecast_slots: a.n("forecast-slots", 0usize)?,
        forecast_tokens: a.n("forecast-tokens", 64usize)?,
        prefill_tail,
        rate_reservoir: a.n("rate-reservoir", 0.0f32)?,
        rate_eta: a.n("rate-eta", 0.2f32)?,
        max_experts: a.n("max-experts", 0usize)?,
        hook: None,
        bundle_reads: a.n("bundles", 0usize)?,
    })
}

fn kv_mode(a: &Args) -> Result<KvMode> {
    KvMode::parse(&a.s("kv", "k8v4")).context("--kv must be k8v4, q4 or f32")
}

fn bytes_arg(a: &Args, key: &str, default: f64, unit: f64) -> Result<usize> {
    let amount = a.n(key, default)?;
    let bytes = amount * unit;
    anyhow::ensure!(
        amount.is_finite() && amount >= 0.0 && bytes < usize::MAX as f64,
        "--{key} must be a finite, nonnegative size representable in bytes"
    );
    Ok(bytes as usize)
}

fn load_model(a: &Args) -> Result<Model> {
    let dir = PathBuf::from(a.req("pack")?);
    let cache_bytes = bytes_arg(a, "cache-mb", 1024.0, 1e6)?;
    // `m` is only mutated when the pjrt feature attaches an accelerator
    #[allow(unused_mut)]
    let mut m = match a.s("base", "ram").as_str() {
        "ram" => Model::load,
        "ssd" => Model::load_base_on_ssd,
        o => bail!("--base {o}: use ram or ssd"),
    }(
        &dir,
        cache_bytes,
        a.n("readers", 4usize)?,
        a.on("direct", true),
    )?;
    match a.s("cache-policy", "lru").as_str() {
        "mass" => m.store.track_mass(a.n("half-life", 1024.0f64)?),
        "freq" => m
            .store
            .track_freq(a.n("half-life", 16.0f64)?, a.n("refine-top", 2usize)?),
        "lru" => {}
        o => bail!("--cache-policy {o}: use lru, mass or freq"),
    }
    let floor_mb: f64 = a.n("floor-mb", 0.0)?;
    if floor_mb > 0.0 {
        // technique 9: calibrate gate mass on a text, then pin the most sensitive refinements
        let calib = a
            .req("floor-calib")
            .context("--floor-mb needs --floor-calib FILE")?;
        let tk = tokenizer(&dir)?;
        let mut ids = encode(&tk, &std::fs::read_to_string(&calib)?)?;
        ids.truncate(a.n("floor-calib-tokens", 2048usize)?);
        let opts = RunOpts {
            decode: Precision::Base,
            prefill_full: false,
            ..Default::default()
        };
        let mut mass = std::collections::HashMap::new();
        for c in ids.chunks(512) {
            let mut s = m.new_session(KvMode::Q4);
            m.forward(&mut s, c, &opts, false);
            for (k, w) in s.mass {
                *mass.entry(k).or_insert(0f32) += w;
            }
        }
        let energy = match a.s("floor-score", "energy").as_str() {
            "energy" => true,
            "mass" => false,
            o => bail!("--floor-score {o}: use energy or mass"),
        };
        let n = m.pin_floor(&mass, (floor_mb * 1e6) as usize, energy);
        m.stats.reset();
        eprintln!(
            "floor: pinned {n} refinements ({:.0} MB) by {}",
            m.store.pinned_bytes() as f64 / 1e6,
            if energy {
                "gate mass x base error"
            } else {
                "gate mass"
            }
        );
    }
    if a.on("gpu", false) {
        #[cfg(feature = "gpu-any")]
        {
            let b = a.s("gpu-backend", "auto");
            eprintln!("gpu: {}", m.enable_gpu(&b, a.n("gpu-slots", 128usize)?)?);
            m.gpu_share = a.n("gpu-share", 1.0f32)?;
        }
        #[cfg(not(feature = "gpu-any"))]
        bail!(
            "--gpu on: this build has no GPU support (build with --features vulkan, cuda or gpu)"
        );
    }
    // a model that runs only on the GPU goes there without being asked; with its experts on the
    // SSD the GPU then holds a quarter of them unless --gpu-experts says otherwise
    let gpu_graph = a.on("gpu-graph", m.cfg.gpu_only());
    let gpu_experts = a.n(
        "gpu-experts",
        if m.cfg.gpu_only() && m.store.base_on_ssd() {
            // the GPU's cache needs room for every expert one row picks
            (m.cfg.experts / 4).max(m.cfg.top_k)
        } else {
            0
        },
    )?;
    if gpu_graph {
        anyhow::ensure!(
            a.n("max-experts", 0usize)? == 0,
            "--max-experts does not work with --gpu-graph, whose graph runs every chosen expert"
        );
        #[cfg(feature = "ggml-gpu")]
        {
            let ctx = a.n("gpu-ctx", 4096usize)?;
            match m.enable_gpu_graph(
                ctx,
                a.n("gpu-sessions", 1usize)?,
                gpu_experts,
                // base-only throughout: the GPU holds experts at 2 bits (Q2_K), as fast as 2 bits
                // and with twice the experts in the same memory
                run_opts(a).is_ok_and(|o| o.decode == Precision::Base && !o.prefill_full),
            ) {
                Ok(info) => {
                    eprintln!("gpu: {info}");
                    #[cfg(feature = "gpu-any")]
                    {
                        m.gpu = None; // experts run inside the graph
                    }
                }
                // asked for a split with the CPU: running on the CPU alone instead is not what
                // was asked for (and a benchmark would measure the wrong thing), so stop
                Err(e) if gpu_experts > 0 || m.cfg.gpu_only() => {
                    bail!("--gpu-graph could not start: {e:#}")
                }
                Err(e) => eprintln!("warning: --gpu-graph unavailable ({e:#}); not using it"),
            }
        }
        #[cfg(not(feature = "ggml-gpu"))]
        bail!("--gpu-graph on: this build has no ggml GPU code (build with --features vulkan or cuda)");
    }
    anyhow::ensure!(
        !m.cfg.gpu_only() || gpu_graph,
        "{} runs only on the GPU for now: leave out --gpu-graph off (and add --gpu-experts N when \
         its experts do not all fit)",
        m.cfg.family
    );
    // a guess that is taken back would make linear attention read the whole session again
    anyhow::ensure!(
        m.cfg.linear.is_none() || a.n("draft", 0usize)? == 0,
        "--draft does not work with {}'s linear attention yet",
        m.cfg.family
    );
    match a.s("npu", "off").as_str() {
        "off" => {}
        #[cfg(feature = "npu")]
        on => {
            let info = m.enable_npu(npu::device(on)?, npu::memory(a)?)?;
            eprintln!("npu: {info}");
        }
        #[cfg(not(feature = "npu"))]
        _ => bail!("--npu: this build has no NPU support (build with --features npu)"),
    }
    if let Some(p) = a.get("pjrt") {
        #[cfg(all(feature = "pjrt", target_os = "linux"))]
        eprintln!("accelerator: {}", tidal_core::pjrt::attach(&mut m, p)?);
        #[cfg(not(all(feature = "pjrt", target_os = "linux")))]
        bail!("--pjrt {p}: this build has no accelerator plugins (build with --features pjrt on Linux)");
    }
    eprintln!(
        "loaded {} ({} layers, {} experts, top-{}): dense {:.2} GB, base planes {:.2} GB {}, low planes {:.2} GB on SSD (reader: {}, direct I/O: {}), kernels: {}",
        m.cfg.family,
        m.cfg.layers,
        m.cfg.experts,
        m.cfg.top_k,
        m.dense_bytes() as f64 / 1e9,
        m.store.base_all().len() as f64 / 1e9,
        if m.store.base_on_ssd() {
            "on SSD (free RAM keeps those in use)"
        } else {
            "in RAM"
        },
        (m.cfg.layers * m.cfg.experts * m.store.low_rec) as f64 / 1e9,
        m.store.io_name(),
        m.store.direct,
        quant::simd_name()
    );
    // up-front fill (TIDAL_FILL=1, --base ssd): before the first prompt, the GPU's experts and
    // RAM's free room follow earlier runs' counts
    if m.store.profile().is_some() {
        if let Ok(o) = run_opts(a) {
            // the GPU's experts first (a plain start loads them at the first prompt anyway),
            // then RAM's free room, up to TIDAL_FILL_LIMIT experts (default: all that fit; the
            // rest are read one at a time while it writes)
            let limit = std::env::var("TIDAL_FILL_LIMIT")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(usize::MAX);
            let t = std::time::Instant::now();
            m.warm(o.decode, 0);
            let gpu = t.elapsed();
            let t = std::time::Instant::now();
            let n = m.warm(o.decode, limit);
            eprintln!(
                "fill: {n} experts read ahead from earlier runs' counts in {:.1?} (the GPU's \
                 in {gpu:.1?} before)",
                t.elapsed()
            );
        }
    }
    Ok(m)
}

fn tokenizer(pack: &Path) -> Result<tokenizers::Tokenizer> {
    tokenizers::Tokenizer::from_file(pack.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("tokenizer: {e}"))
}

/// The token the tokenizer puts in front of a text, if it adds one (Llama's `<s>`).
fn bos_id(tk: &tokenizers::Tokenizer) -> Result<Option<u32>> {
    let with = tk.encode("a", true).map_err(|e| anyhow::anyhow!("{e}"))?;
    let without = tk.encode("a", false).map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok((with.get_ids().len() > without.get_ids().len()).then(|| with.get_ids()[0]))
}

fn encode(tk: &tokenizers::Tokenizer, text: &str) -> Result<Vec<u32>> {
    Ok(tk
        .encode(text, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .get_ids()
        .to_vec())
}

fn main() -> Result<()> {
    let a = Args::parse()?;
    if let Some(t) = a.get("threads") {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t.parse()?)
            .build_global()?;
    }
    match a.cmd.as_str() {
        "pack" => {
            let dt = match a.s("dense", "bf16").as_str() {
                "bf16" => pack::DType::Bf16,
                "q8" => pack::DType::Q8,
                "q4" => pack::DType::Q4,
                "q4k" => pack::DType::GgQ4K,
                "q8_0" => pack::DType::GgQ8_0,
                "q6k" => pack::DType::GgQ6K,
                o => bail!("--dense {o}: use bf16, q8, q4, q4k, q8_0 or q6k"),
            };
            let quant = match a.s("quant", "rtn").as_str() {
                "rtn" => quant::QuantMethod::Rtn,
                "search" => quant::QuantMethod::Search,
                o => bail!("--quant {o}: use rtn or search"),
            };
            let src = PathBuf::from(a.req("src")?);
            let channel_order = match a.get("channel-order") {
                Some(f) => {
                    let cj: serde_json::Value =
                        serde_json::from_str(&std::fs::read_to_string(src.join("config.json"))?)?;
                    let c = tidal_core::config::ModelConfig::from_hf(&cj)?;
                    Some(bundles::read_order(
                        Path::new(f),
                        c.layers * c.experts,
                        c.inter,
                    )?)
                }
                None => None,
            };
            let opts = pack::PackOpts {
                dense: dt,
                quant,
                alpha: a.n("alpha", 0.5f32)?,
                bundles: a.n("bundles", 0usize)?,
                channel_order,
            };
            pack::pack_with(&src, Path::new(&a.req("out")?), &opts)
        }
        "info" => {
            let meta = pack::PackMeta::load(Path::new(&a.req("pack")?))?;
            println!("{}", serde_json::to_string_pretty(&meta.config)?);
            println!(
                "dense {} bytes ({:?}), base_rec {}, low_rec {}",
                meta.dense_bytes, meta.dense_dtype, meta.base_rec, meta.low_rec
            );
            Ok(())
        }
        "profile" => cmd_profile(&a),
        "bundle-order" => cmd_bundle_order(&a),
        "run" => cmd_run(&a),
        "ppl" => cmd_ppl(&a),
        "pass-cost" => cmd_pass_cost(&a),
        "logits" => cmd_logits(&a),
        "bench" => cmd_bench(&a),
        "tasks" => cmd_tasks(&a),
        "gen" => cmd_gen(&a),
        "devices" => cmd_devices(&a),
        #[cfg(feature = "npu")]
        "npu" => npu::cmd_npu(&a),
        "power" => cmd_power(&a),
        "serve" => server::cmd_serve(&a),
        "version" | "-V" | "--version" => {
            // release.yml sets TIDAL_VERSION for the programs GitHub builds
            let v = option_env!("TIDAL_VERSION")
                .unwrap_or(concat!(env!("CARGO_PKG_VERSION"), " (built from source)"));
            println!("tidal {v}");
            Ok(())
        }
        "stage-serve" => stage::cmd_serve(&a),
        "stage-run" => stage::cmd_run(&a),
        "help" | "-h" | "--help" => {
            println!("{}", usage());
            Ok(())
        }
        other => {
            eprintln!("{}", usage());
            bail!("unknown command {other:?}")
        }
    }
}

/// The usage text is the `//!` header of this file, so the two cannot drift apart.
fn usage() -> String {
    include_str!("main.rs")
        .lines()
        .skip_while(|l| !l.starts_with("//!"))
        .take_while(|l| l.starts_with("//!"))
        .map(|l| l.trim_start_matches("//!"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn cmd_tasks(a: &Args) -> Result<()> {
    let m = load_model(a)?;
    let tk = tokenizer(Path::new(&a.req("pack")?))?;
    let prompt = std::fs::read_to_string(a.req("prompt-file")?)?;
    let mut tasks: Vec<serde_json::Value> = std::fs::read_to_string(a.req("tasks")?)?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    tasks.truncate(a.n("limit", usize::MAX)?);
    let taus: Vec<f32> = match a.get("pod") {
        Some(s) if !s.is_empty() => s
            .split(',')
            .map(|x| x.trim().parse())
            .collect::<Result<_, _>>()?,
        _ => Vec::new(),
    };
    let r = tasks::Runner {
        m: &m,
        tk: &tk,
        kv: kv_mode(a)?,
        max_tokens: a.n("max-tokens", 64usize)?,
        base: run_opts(a)?,
    };
    let mut out = std::io::BufWriter::new(std::fs::File::create(a.req("out")?)?);
    tasks::run(&r, &prompt, &tasks, &taus, &mut out)
}

/// `--prefix-blocks`, or as many blocks of this model's KV as fit 1 GiB: with a fixed count, f32
/// KV held 17 GB for OLMoE.
fn prefix_blocks(a: &Args, m: &Model, kv: KvMode) -> Result<usize> {
    let block = tidal_core::kv::BLOCK * m.new_session(kv).kv.bytes_per_token();
    a.n("prefix-blocks", ((1usize << 30) / block).max(1))
}

fn cmd_gen(a: &Args) -> Result<()> {
    let mut m = load_model(a)?;
    let kv = kv_mode(a)?;
    if a.on("prefix-cache", true) {
        let cap = prefix_blocks(a, &m, kv)?;
        m.enable_prefix_cache(kv, cap);
    }
    let tk = tokenizer(Path::new(&a.req("pack")?))?;
    let opts = run_opts(a)?;
    let prompts: Vec<serde_json::Value> = std::fs::read_to_string(a.req("prompts")?)?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    let r = tasks::Runner {
        m: &m,
        tk: &tk,
        kv,
        max_tokens: 64,
        base: opts,
    };
    let mut out = std::io::BufWriter::new(std::fs::File::create(a.req("out")?)?);
    tasks::gen(&r, &prompts, a.n("draft", 0)?, &mut out)
}

fn cmd_bundle_order(a: &Args) -> Result<()> {
    let m = load_model(a)?;
    let tk = tokenizer(Path::new(&a.req("pack")?))?;
    let ids = encode(&tk, &std::fs::read_to_string(a.req("text")?)?)?;
    let (n, len) = (a.n("seqs", 8usize)?, a.n("seq-len", 128usize)?);
    let stride = (ids.len() / n.max(1)).max(len);
    let seqs: Vec<Vec<u32>> = (0..n)
        .filter_map(|i| ids.get(i * stride..i * stride + len).map(|s| s.to_vec()))
        .collect();
    if seqs.is_empty() {
        bail!("--text is shorter than one --seq-len");
    }
    let t0 = Instant::now();
    let orders = bundles::calibrate(&m, &seqs, a.n("per-expert", 24usize)?);
    bundles::write_order(Path::new(&a.req("out")?), &orders)?;
    eprintln!(
        "channel order for {} experts from {} tokens in {:.0}s",
        orders.len(),
        seqs.len() * len,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn cmd_run(a: &Args) -> Result<()> {
    let m = load_model(a)?;
    let opts = run_opts(a)?;
    let tk = tokenizer(Path::new(&a.req("pack")?))?;
    let ids = encode(&tk, &a.req("prompt")?)?;
    let n: usize = a.n("n", 64)?;
    let mut s = m.new_session(kv_mode(a)?);
    let t0 = Instant::now();
    let mut logits = m.prefill(&mut s, &ids, &opts, false);
    let tp = t0.elapsed().as_secs_f64();
    let b0 = m.store.stats.bytes_read.load(Relaxed);
    let mut out = Vec::new();
    let mut guess = Guesser::new(a.n("draft", 0)?, &ids);
    let t1 = Instant::now();
    for _ in 0..n {
        let t = argmax(&logits);
        if m.cfg.eos.contains(&t) {
            break;
        }
        out.push(t);
        logits = m.next_logits(&mut s, t, &opts, &mut guess);
    }
    let td = t1.elapsed().as_secs_f64();
    println!(
        "{}",
        tk.decode(&out, true).map_err(|e| anyhow::anyhow!("{e}"))?
    );
    let st = &m.stats;
    eprintln!(
        "prefill {} tok in {:.2}s ({:.1} tok/s); decode {} tok in {:.2}s ({:.2} tok/s); top-{} refined {:.1}%; SSD {:.1} MB/token in decode",
        ids.len(),
        tp,
        ids.len() as f64 / tp,
        out.len(),
        td,
        out.len() as f64 / td,
        opts.refine_top,
        100.0 * st.cand_refined.load(Relaxed) as f64 / st.cand_uses.load(Relaxed).max(1) as f64,
        (m.store.stats.bytes_read.load(Relaxed) - b0) as f64 / 1e6 / (out.len().max(1)) as f64
    );
    let base = m.store.stats.base_bytes_read.load(Relaxed);
    if base > 0 {
        // what the base reader threads fetched over the whole run, prompt included
        eprintln!(
            "base planes from the SSD: {:.2} GB in {:.2}s ({:.2} GB/s over the run)",
            base as f64 / 1e9,
            tp + td,
            base as f64 / 1e9 / (tp + td)
        );
    }
    if guess.guessed > 0 {
        let (one, more) = guess.cost();
        eprintln!(
            "{} passes, {} tokens guessed; a pass takes {:.1} ms and {:.1} ms more per guess",
            guess.passes,
            guess.guessed,
            one * 1e3,
            more * 1e3
        );
    }
    print_gpu_cache(&m);
    Ok(())
}

/// Time one forward pass of n tokens at once (as guess-ahead checks n guesses), for each n in
/// `--ns`, after a `--prompt-len`-token prompt; each pass is rolled back so every one starts from
/// the same position. Prints one JSON line with the median ms per pass for each n.
fn cmd_pass_cost(a: &Args) -> Result<()> {
    let m = load_model(a)?;
    let opts = run_opts(a)?;
    let ns: Vec<usize> = a
        .s("ns", "1,2,3,4,5,8")
        .split(',')
        .map(|v| v.trim().parse::<usize>())
        .collect::<std::result::Result<_, _>>()
        .context("--ns is a list of token counts, like 1,2,4,8")?;
    let reps: usize = a.n("reps", 5)?;
    let plen: usize = a.n("prompt-len", 64)?;
    let vocab = m.cfg.vocab as u32;
    // fixed, ordinary-looking token ids: the cost does not depend on which tokens they are
    let tok = |i: usize| ((i as u32).wrapping_mul(2_654_435_761) >> 8) % vocab.min(32_000);
    let prompt: Vec<u32> = (0..plen).map(tok).collect();
    let mut s = m.new_session(kv_mode(a)?);
    m.prefill(&mut s, &prompt, &opts, false);
    let base = s.kv.len;
    let mut rows = Vec::new();
    for &n in &ns {
        anyhow::ensure!(n > 0, "--ns entries must be at least 1");
        let toks: Vec<u32> = (0..n).map(|i| tok(plen + i)).collect();
        let mut ms = Vec::new();
        for r in 0..=reps {
            let t0 = Instant::now();
            m.forward(&mut s, &toks, &opts, true);
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            s.rollback(base);
            if r > 0 {
                ms.push(dt); // the first pass of each n warms up and is not counted
            }
        }
        ms.sort_by(|x, y| x.total_cmp(y));
        let med = ms[ms.len() / 2];
        eprintln!(
            "{n} tokens per pass: {med:.2} ms ({:.2} ms per token)",
            med / n as f64
        );
        rows.push(serde_json::json!({"n": n, "ms": med, "ms_per_token": med / n as f64}));
    }
    println!(
        "{}",
        serde_json::json!({"prompt_len": plen, "reps": reps, "mode": a.s("mode", "tidal"), "passes": rows})
    );
    Ok(())
}

fn print_gpu_cache(m: &Model) {
    if let Some((evals, passes, loads)) = m.gpu_cache_stats() {
        eprintln!(
            "GPU expert cache: {evals} batches took {passes} passes ({:.2} each), {loads} experts loaded",
            passes as f64 / evals.max(1) as f64
        );
    }
}

fn cmd_logits(a: &Args) -> Result<()> {
    let m = load_model(a)?;
    let opts = run_opts(a)?;
    let ids: Vec<u32> = if let Some(s) = a.get("ids") {
        s.split(',')
            .map(|x| x.trim().parse())
            .collect::<Result<_, _>>()?
    } else {
        encode(&tokenizer(Path::new(&a.req("pack")?))?, &a.req("text-in")?)?
    };
    anyhow::ensure!(!ids.is_empty(), "no input tokens");
    let mut s = m.new_session(kv_mode(a)?);
    let stepwise = a.on("stepwise", false);
    let v = m.cfg.vocab;
    let logits: Vec<f32> = if stepwise {
        let mut all = Vec::new();
        for &t in &ids {
            all.extend(m.forward(&mut s, &[t], &opts, false));
        }
        all
    } else {
        m.prefill(&mut s, &ids, &opts, true)
    };
    let n = ids.len();
    let rows: Vec<serde_json::Value> = (0..n)
        .map(|i| {
            let l = &logits[i * v..(i + 1) * v];
            let mut idx: Vec<usize> = (0..v).collect();
            idx.sort_by(|&x, &y| l[y].partial_cmp(&l[x]).unwrap_or(std::cmp::Ordering::Equal));
            serde_json::json!({"top": idx[..10].iter().map(|&j| (j, l[j])).collect::<Vec<_>>()})
        })
        .collect();
    let last = &logits[(n - 1) * v..n * v];
    let j = serde_json::json!({"ids": ids, "positions": rows, "last_logits": last});
    std::fs::write(a.req("out")?, serde_json::to_string(&j)?)?;
    Ok(())
}

fn cmd_profile(a: &Args) -> Result<()> {
    let dir = PathBuf::from(a.req("pack")?);
    let t0 = Instant::now();
    let p = profile::build(&dir, a.n("samples", 10usize)?)?;
    let meta = pack::PackMeta::load(&dir)?;
    let c = &meta.config;
    // report the spread of the scores
    let mut s: Vec<f32> = (0..c.layers)
        .flat_map(|l| (0..c.experts).map(move |e| (l, e)))
        .map(|(l, e)| p.score(l, e))
        .collect();
    s.sort_by(f32::total_cmp);
    let q = |f: f64| s[((s.len() - 1) as f64 * f) as usize];
    println!(
        "{}",
        serde_json::json!({
            "profile": dir.join(profile::FILE).display().to_string(),
            "experts": s.len(),
            "score_min": q(0.0), "score_p10": q(0.1), "score_median": q(0.5),
            "score_p90": q(0.9), "score_max": q(1.0),
            "seconds": t0.elapsed().as_secs_f64(),
        })
    );
    Ok(())
}

fn cmd_ppl(a: &Args) -> Result<()> {
    let m = load_model(a)?;
    let opts = run_opts(a)?;
    let pack = PathBuf::from(a.req("pack")?);
    let tk = tokenizer(&pack)?;
    let text = std::fs::read_to_string(a.req("text")?)?;
    let mut ids = encode(&tk, &text)?;
    let max: usize = a.n("max-tokens", 2048)?;
    ids.truncate(max);
    let ctx: usize = a.n("ctx", 512)?;
    let prefix: usize = a.n("prefix", 64)?;
    // the first `prefix` tokens of each chunk are context only; scoring starts after them
    anyhow::ensure!(prefix >= 1, "--prefix must be at least 1");
    let kv = kv_mode(a)?;
    let mut nll = 0f64;
    let mut cnt = 0usize;
    let mut agree_n = 0usize;
    let t0 = Instant::now();
    let mut dec_tokens = 0usize;
    let mut dec_s = 0f64;
    let b0 = m.store.stats.bytes_read.load(Relaxed);
    let mut pre_bytes = 0u64;
    let (mut pre_s, mut pre_tokens) = (0f64, 0usize);
    // as llama-perplexity does: each window starts with BOS when the tokenizer adds one
    // (Llama and Mixtral expect it; without it the first positions, and the scores, go wrong)
    let bos = bos_id(&tk)?;
    for chunk in ids.chunks(ctx) {
        if chunk.len() <= prefix + 1 {
            continue;
        }
        let mut owned;
        let chunk = match bos {
            Some(b) => {
                owned = chunk.to_vec();
                owned[0] = b;
                &owned[..]
            }
            None => chunk,
        };
        let mut s = m.new_session(kv);
        let pb = m.store.stats.bytes_read.load(Relaxed);
        let tp = Instant::now();
        let mut logits = m.prefill(&mut s, &chunk[..prefix], &opts, false);
        pre_s += tp.elapsed().as_secs_f64();
        pre_tokens += prefix;
        pre_bytes += m.store.stats.bytes_read.load(Relaxed) - pb;
        let td = Instant::now();
        for i in prefix..chunk.len() {
            nll -= logprob(&logits, chunk[i]);
            if argmax(&logits) == chunk[i] {
                agree_n += 1;
            }
            cnt += 1;
            if i + 1 < chunk.len() {
                logits = m.forward(&mut s, &[chunk[i]], &opts, false);
                dec_tokens += 1;
            }
        }
        dec_s += td.elapsed().as_secs_f64();
    }
    let st = &m.stats;
    let ppl = (nll / cnt.max(1) as f64).exp();
    let dec_bytes = (m.store.stats.bytes_read.load(Relaxed) - b0 - pre_bytes) as f64;
    let res = serde_json::json!({
        "mode": a.s("mode", "tidal"), "budget_mb": opts.budget_bytes as f64 / 1e6, "refine_top": opts.refine_top,
        "kv": a.s("kv", "k8v4"), "lookahead": opts.lookahead, "cache_mb": a.n("cache-mb", 1024.0f64)?,
        "refine_rank": format!("{:?}", opts.refine_rank), "use_resident": opts.use_resident,
        "profile": m.profile.is_some(),
        "tokens_scored": cnt, "ppl": ppl, "top1_acc": agree_n as f64 / cnt.max(1) as f64,
        "cand_refined_pct": 100.0 * st.cand_refined.load(Relaxed) as f64 / st.cand_uses.load(Relaxed).max(1) as f64,
        "all_refined_pct": 100.0 * st.all_refined.load(Relaxed) as f64 / st.all_uses.load(Relaxed).max(1) as f64,
        "cand_partial_pct": 100.0 * st.cand_partial.load(Relaxed) as f64 / st.cand_uses.load(Relaxed).max(1) as f64,
        "cand_bundle_frac": st.cand_bundles.load(Relaxed) as f64 / (st.cand_uses.load(Relaxed).max(1) * m.store.nb as u64) as f64,
        "decode_ssd_mb_per_token": dec_bytes / 1e6 / dec_tokens.max(1) as f64,
        "decode_tok_s": dec_tokens as f64 / dec_s.max(1e-9),
        "seconds": t0.elapsed().as_secs_f64(),
        "prefill": a.s("prefill", "full"), "prefill_tok_s": pre_tokens as f64 / pre_s.max(1e-9),
        "prefill_ssd_mb": pre_bytes as f64 / 1e6, "floor_mb": m.store.pinned_bytes() as f64 / 1e6,
        "forecast_slots": opts.forecast_slots,
        "rate_reservoir": opts.rate_reservoir, "rate_eta": opts.rate_eta,
        "rate_lambda_end": m.rate.lock().lambda,
        "layer_cand_refined_pct": st.layer_cand.lock().iter()
            .map(|&(c, r)| (1000.0 * r as f64 / c.max(1) as f64).round() / 10.0).collect::<Vec<_>>(),
    });
    println!("{}", res);
    print_gpu_cache(&m);
    Ok(())
}

const PROMPTS: [&str; 8] = [
    "Write a Python function that parses a CSV file of orders and returns the total revenue per customer, then explain how to test it.",
    "You are a travel agent. Plan a three day trip to Kyoto in autumn for a family of four, with a daily schedule and a budget.",
    "Summarise the main causes of the French Revolution and explain which one historians consider most important, with reasons.",
    "Explain how a hash map works, including collision handling, resizing and the expected time complexity of each operation.",
    "Draft a polite email to a landlord asking for the heating in the flat to be repaired before the weekend.",
    "Describe the water cycle to a ten year old, then list three experiments they can do at home to see each stage.",
    "A shop sells pens at 12 rupees each and notebooks at 45 rupees each. A student buys 7 pens and 3 notebooks. Work out the total step by step.",
    "Compare TCP and UDP for a multiplayer game server, and recommend one for player position updates and one for chat messages.",
];

fn cmd_devices(a: &Args) -> Result<()> {
    if a.on("gpu", false) {
        #[cfg(feature = "gpu-any")]
        {
            let list = tidal_core::experts_gpu::adapters();
            if list.is_empty() {
                bail!("no GPU found (a Vulkan, DirectX 12 or Metal driver is needed)");
            }
            for d in list {
                println!("{d}");
            }
            return Ok(());
        }
        #[cfg(not(feature = "gpu-any"))]
        bail!("this build has no GPU support (build with --features vulkan, cuda or gpu)");
    }
    cmd_devices_pjrt(a)
}

#[cfg(all(feature = "pjrt", target_os = "linux"))]
fn cmd_devices_pjrt(a: &Args) -> Result<()> {
    let p = a.req("pjrt")?;
    let d = tidal_core::pjrt::Device::open(&p)?;
    println!("{}", d.info);
    Ok(())
}

#[cfg(not(all(feature = "pjrt", target_os = "linux")))]
fn cmd_devices_pjrt(_a: &Args) -> Result<()> {
    bail!("this build has no accelerator plugins; build with --features pjrt on Linux")
}

/// A long, fixed agent system prompt, so several agents share a real prefix.
fn latency_percentile(sorted_ms: &[f64], quantile: f64) -> Option<f64> {
    let end = sorted_ms.len().checked_sub(1)?;
    let rank = quantile * end as f64;
    let low = rank.floor() as usize;
    let high = rank.ceil() as usize;
    Some(sorted_ms[low] + (sorted_ms[high] - sorted_ms[low]) * rank.fract())
}

fn system_prompt() -> String {
    let tools = [
        ("search_web", "query: string", "Searches the web and returns the ten best results with titles, links and short excerpts."),
        ("read_file", "path: string", "Reads a text file from the workspace and returns its contents, up to one megabyte."),
        ("write_file", "path: string, text: string", "Writes text to a file in the workspace, replacing any earlier contents."),
        ("run_python", "code: string", "Runs Python code in a sandbox with no network access and returns standard output and errors."),
        ("list_dir", "path: string", "Lists the files and folders in a directory with their sizes and modification times."),
        ("send_message", "to: string, text: string", "Sends a chat message to a named teammate; only use it when the user has asked you to."),
        ("calendar_find", "day: string", "Returns the events on a given day with their start and end times and attendees."),
        ("calculator", "expression: string", "Evaluates an arithmetic expression exactly and returns the result as a decimal number."),
    ];
    let mut p = String::from(
        "You are a careful assistant agent working for one user. Think step by step, keep answers short, \
         and say plainly when you are not sure. You can call the tools below by writing a JSON object \
         with the tool name and arguments on its own line. Never invent tool results.\n\nTools:\n",
    );
    for (n, args, d) in tools {
        p.push_str(&format!("- {n}({args}): {d}\n"));
    }
    p.push_str(
        "\nRules: check facts with a tool before stating them; never send messages or change files \
         unless the user asked; when a tool fails, explain what failed and try another way once; \
         keep a short plan at the top of each answer and update it as you go.\n\nUser request: ",
    );
    p
}

fn cmd_bench(a: &Args) -> Result<()> {
    let mut m = load_model(a)?;
    let prefix_cache = a.on("prefix-cache", false);
    let shared_prefix = a.on("shared-prefix", false);
    if prefix_cache {
        let kv = kv_mode(a)?;
        let cap = prefix_blocks(a, &m, kv)?;
        m.enable_prefix_cache(kv, cap);
    }
    let mut opts = run_opts(a)?;
    let pack = PathBuf::from(a.req("pack")?);
    let tk = tokenizer(&pack)?;
    let n_agents: usize = a.n("agents", 4)?;
    // technique 6: agent 0 is the one a person is waiting on and gets --fg-share of the budget
    let priority = a.on("priority", false);
    let fg_share: f64 = a.n("fg-share", 0.75)?;
    let weights: Vec<f64> = (0..n_agents)
        .map(|i| {
            if !priority || n_agents == 1 {
                1.0
            } else if i == 0 {
                fg_share
            } else {
                (1.0 - fg_share) / (n_agents - 1) as f64
            }
        })
        .collect();
    // tool returns: on resume, prefill this many tokens of tool output before decoding again
    let tool_tokens: usize = a.n("tool-tokens", 0)?;
    // technique 7: read a paused agent's working set back this many steps before it resumes
    let restore = a.on("restore", false);
    let restore_lead: usize = a.n("restore-lead", 2)?;
    let mut gov = a.on("power-aware", false).then(|| {
        tidal_core::power::Governor::new(
            power_cfg(a).unwrap_or_default(),
            opts.budget_bytes,
            a.n("power-every", 32u64).unwrap_or(32),
        )
    });
    let tokens: usize = a.n("tokens", 64)?;
    let pause_every: usize = a.n("pause-every", 16)?;
    let pause_len: usize = a.n("pause-len", 8)?;
    // tool returns that miss their prediction: each pause lasts pause_len plus an offset in
    // [-jitter, +jitter] (deterministic), while restore and KV prefetch plan for pause_len
    let jitter: usize = a.n("pause-jitter", 0)?;
    // all agents pause and return at the same steps (overlapping returns)
    let pause_sync = a.on("pause-sync", false);
    // deadline-aware KV restore: read a paused agent's KV back this many steps before it is
    // expected back (0: at resume, as before)
    let kv_lead: usize = a.n("kv-lead", 0)?;
    let lending = a.on("lending", true);
    let ctx: usize = a.n("ctx", 4096)?;
    let kv = kv_mode(a)?;
    let sys = if shared_prefix {
        system_prompt()
    } else {
        String::new()
    };
    let prompts: Vec<Vec<u32>> = (0..n_agents)
        .map(|i| {
            let ids = encode(&tk, &format!("{sys}{}", PROMPTS[i % PROMPTS.len()]))?;
            anyhow::ensure!(!ids.is_empty(), "agent {i} has an empty prompt");
            let context = ids
                .len()
                .checked_add(tokens)
                .context("context length overflow")?;
            anyhow::ensure!(
                context <= ctx,
                "agent {i} needs {context} context tokens, exceeding --ctx {ctx}"
            );
            anyhow::ensure!(
                context <= m.max_ctx(),
                "agent {i} needs {context} context tokens, exceeding the limit of {} (the model's, or --gpu-ctx)",
                m.max_ctx()
            );
            Ok(ids)
        })
        .collect::<Result<_>>()?;
    let explicit_budget = bytes_arg(a, "mem-gb", 0.0, 1e9)?;
    let reserve = bytes_arg(a, "reserve-mb", 300.0, 1e6)?;
    let budget = if explicit_budget > 0 {
        explicit_budget
    } else {
        // no budget given: size it so the cache gets --cache-mb with all agents active
        let kv_per_token = m.new_session(kv).kv.bytes_per_token();
        let kv_bytes = n_agents
            .checked_mul(ctx)
            .and_then(|tokens| tokens.checked_mul(kv_per_token))
            .context("KV reservation exceeds the addressable byte range")?;
        let cache_bytes = bytes_arg(a, "cache-mb", 1024.0, 1e6)?;
        [
            m.dense_bytes(),
            m.store.base_bytes_total(),
            reserve,
            kv_bytes,
            cache_bytes,
        ]
        .into_iter()
        .try_fold(0usize, usize::checked_add)
        .context("bench memory budget exceeds the addressable byte range")?
    };
    let spill = PathBuf::from(a.s("spill-dir", &default_spill_dir().display().to_string()));
    let mut eng = sched::Engine::new(
        m,
        n_agents,
        kv,
        ctx,
        budget,
        reserve,
        lending,
        a.n("guard", 0.25f64)?,
        spill,
    )?;
    eng.lend_min_pause = a.n("lend-min-pause", 0.0f64)?;
    eng.incremental_spill = match a.s("spill", "incremental").as_str() {
        "incremental" => true,
        "full" => false,
        o => bail!("--spill {o}: use incremental or full"),
    };
    eng.kv_used = match a.s("kv-account", "reserve").as_str() {
        "reserve" => false,
        "used" => true,
        o => bail!("--kv-account {o}: use reserve or used"),
    };
    if restore {
        eng.restore_slots = a.n("restore-slots", 256usize)?;
        eng.restore_protect = a.n("restore-protect", 64u64)?;
    }
    let cap0 = eng.model.store.capacity();
    eprintln!(
        "bench: {} agents x {} tokens, budget {:.2} GB, cache {:.0} MB with all active, KV reservation {:.0} MB/agent, lending {}",
        n_agents,
        tokens,
        budget as f64 / 1e9,
        cap0 as f64 / 1e6,
        eng.kv_reserve as f64 / 1e6,
        lending
    );
    // as llama-bench's warmup run: read every expert's refinement that fits before the clock starts
    if a.on("warm", false) {
        let (store, cfg) = (&eng.model.store, &eng.model.cfg);
        for l in 0..cfg.layers {
            for e in 0..cfg.experts {
                store.fetch_blocking(l, e);
            }
        }
        store.drain();
    }
    // Time prompt forward passes and prefix reuse. Wait for speculative reads before
    // taking the prefill I/O snapshot, and report the wait separately.
    let prefill_start_bytes = eng.model.store.stats.bytes_read.load(Relaxed);
    let ptoks: usize = prompts.iter().map(Vec::len).sum();
    let mut last = Vec::with_capacity(n_agents);
    let mut reused = 0;
    let tp = Instant::now();
    for (i, ids) in prompts.iter().enumerate() {
        anyhow::ensure!(
            eng.reserve_for(i, ids.len()),
            "--mem-gb is too small for the agents' prompts"
        );
        let sess = &mut eng.agents[i].sess;
        let r = eng.model.reuse_prefix(sess, ids);
        reused += r;
        last.push(eng.model.prefill(sess, &ids[r..], &opts, false));
    }
    eng.rebalance();
    let prefill_s = tp.elapsed().as_secs_f64();
    let t_drain = Instant::now();
    eng.model.store.drain();
    let prefill_drain_s = t_drain.elapsed().as_secs_f64();
    let kv_private_after_prefill: usize = eng.agents.iter().map(|g| g.sess.kv.bytes()).sum();
    let prefill_mb =
        (eng.model.store.stats.bytes_read.load(Relaxed) - prefill_start_bytes) as f64 / 1e6;
    eng.model.stats.reset();
    for g in eng.agents.iter_mut() {
        g.sess.cand_uses = 0;
        g.sess.cand_refined = 0;
    }
    let tool_ids: Vec<Vec<u32>> = (0..n_agents)
        .map(|i| encode(&tk, &tool_output(i, tool_tokens)))
        .collect::<Result<_>>()?;
    let (mut tool_s, mut tool_bytes, mut tool_n) = (0f64, 0u64, 0usize);
    // --force FILE: feed each agent the token streams of an earlier run (`--outs`, usually from
    // --mode full) instead of its own greedy picks, and score them: a quality measure per agent
    // that does not depend on where greedy outputs first diverge
    // --force-text FILE does the same with real text: agent i reads tokens from the i-th quarter
    let forced: Option<Vec<Vec<u32>>> = match (a.get("force"), a.get("force-text")) {
        (Some(p), _) => Some(serde_json::from_str(&std::fs::read_to_string(p)?)?),
        (None, Some(p)) => {
            let ids = encode(&tk, &std::fs::read_to_string(p)?)?;
            let step = ids.len() / n_agents.max(1);
            Some(
                (0..n_agents)
                    .map(|i| ids[i * step..(i * step + tokens).min(ids.len())].to_vec())
                    .collect(),
            )
        }
        (None, None) => None,
    };
    if let Some(f) = &forced {
        anyhow::ensure!(
            f.len() >= n_agents && f.iter().all(|v| v.len() >= tokens),
            "--force: need {n_agents} streams of at least {tokens} tokens"
        );
    }
    let mut nll = vec![0f64; n_agents];
    let pick = |i: usize, k: usize, l: &[f32]| match &forced {
        Some(f) => f[i][k],
        None => argmax(l),
    };
    let b0 = eng.model.store.stats.bytes_read.load(Relaxed);
    let mut produced = vec![0usize; n_agents];
    let mut resume_at = vec![0usize; n_agents];
    let mut expect_at = vec![0usize; n_agents];
    let mut pause_no = vec![0usize; n_agents];
    let (mut resume_s, mut resume_n, mut early, mut late) = (0f64, 0usize, 0usize, 0usize);
    let e0 = tidal_core::power::energy_j();
    let mut step = 0usize;
    let mut cap_sum = 0f64;
    let mut cap_n = 0f64;
    let td = Instant::now();
    let mut dec_s = 0f64;
    let mut forward_ms: Vec<f64> = Vec::new();
    let mut outs: Vec<Vec<u32>> = vec![Vec::new(); n_agents];
    let batch = a.on("batch", false);
    let mut kv_waits = 0usize;
    while produced.iter().any(|&p| p < tokens) {
        if let Some(g) = &mut gov {
            opts.budget_bytes = g.budget(0);
        }
        // resume agents whose pause is over; restore working sets of those about to resume
        eng.clock = step as u64;
        for i in 0..n_agents {
            if restore && eng.agents[i].paused && step + restore_lead == expect_at[i] {
                eng.prepare_resume(i);
            }
            if kv_lead > 0 && eng.agents[i].paused && step + kv_lead >= expect_at[i] {
                eng.prefetch_kv(i)?;
            }
            if eng.agents[i].paused && step >= resume_at[i] {
                // time until the agent can decode again (KV restore unless prefetched)
                let tr = Instant::now();
                eng.resume(i)?;
                resume_s += tr.elapsed().as_secs_f64();
                resume_n += 1;
                if tool_tokens > 0 && produced[i] < tokens && !eng.reserve_for(i, tool_tokens) {
                    // no RAM for the tool output's KV yet: hold the agent back a step
                    eng.pause(i)?;
                    resume_at[i] = step + 1;
                    kv_waits += 1;
                    continue;
                }
                if tool_tokens > 0 && produced[i] < tokens {
                    // the tool's output arrives: prefill it (this is where a person waits)
                    let (ts, tb) = (
                        Instant::now(),
                        eng.model.store.stats.bytes_read.load(Relaxed),
                    );
                    let sess = &mut eng.agents[i].sess;
                    last[i] = eng.model.prefill(sess, &tool_ids[i], &opts, false);
                    tool_s += ts.elapsed().as_secs_f64();
                    tool_bytes += eng.model.store.stats.bytes_read.load(Relaxed) - tb;
                    tool_n += 1;
                }
            }
        }
        let mut active: Vec<usize> = (0..n_agents)
            .filter(|&i| !eng.agents[i].paused && produced[i] < tokens)
            .collect();
        // backpressure: an agent whose next KV page does not fit even with an empty cache waits
        let before = active.len();
        active.retain(|&i| eng.reserve_for(i, 1));
        kv_waits += before - active.len();
        anyhow::ensure!(
            !active.is_empty() || before == 0,
            "out of RAM for KV: every active agent is waiting for a page"
        );
        eng.rebalance();
        let shares = model::split_shares(
            &weights,
            &(0..n_agents)
                .map(|i| active.contains(&i))
                .collect::<Vec<_>>(),
            opts.priority_floor as f64,
        );
        if batch && !active.is_empty() {
            // one forward pass for every active agent (continuous batching)
            let toks: Vec<(usize, u32)> = active
                .iter()
                .enumerate()
                .map(|(k, &i)| (k, pick(i, produced[i], &last[i])))
                .collect();
            for (k, &i) in active.iter().enumerate() {
                nll[i] -= logprob(&last[i], toks[k].1);
            }
            let model = &eng.model;
            let mut sess: Vec<&mut model::Session> = eng
                .agents
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| active.contains(i))
                .map(|(_, a)| &mut a.sess)
                .collect();
            let mut o = opts.clone();
            if priority {
                o.priority = active.iter().map(|&i| weights[i] as f32).collect();
            }
            let ts = Instant::now();
            let out = model.forward_batch(&mut sess, &toks, &o, false);
            dec_s += ts.elapsed().as_secs_f64();
            forward_ms.push(ts.elapsed().as_secs_f64() * 1000.0);
            for (k, &i) in active.iter().enumerate() {
                outs[i].push(toks[k].1);
                last[i] = out[k].clone();
                produced[i] += 1;
                cap_sum += eng.model.store.capacity() as f64;
                cap_n += 1.0;
            }
        } else {
            for &i in &active {
                let t = pick(i, produced[i], &last[i]);
                nll[i] -= logprob(&last[i], t);
                outs[i].push(t);
                let mut o = opts.clone();
                if priority {
                    // this agent's share of the step's budget (B per active agent in total)
                    o.budget_bytes =
                        (opts.budget_bytes as f64 * active.len() as f64 * shares[i]) as usize;
                }
                let ts = Instant::now();
                let sess = &mut eng.agents[i].sess;
                last[i] = eng.model.forward(sess, &[t], &o, false);
                dec_s += ts.elapsed().as_secs_f64();
                forward_ms.push(ts.elapsed().as_secs_f64() * 1000.0);
                produced[i] += 1;
                cap_sum += eng.model.store.capacity() as f64;
                cap_n += 1.0;
            }
        }
        if let Some(g) = &mut gov {
            g.budget(active.len() as u64);
        }
        // agents pause at staggered points to mimic tool calls
        for &i in &active {
            if pause_every > 0
                && pause_len > 0
                && (produced[i]
                    + if pause_sync {
                        0
                    } else {
                        i * pause_every / n_agents.max(1)
                    })
                .is_multiple_of(pause_every)
                && produced[i] < tokens
            {
                eng.pause(i)?;
                expect_at[i] = step + pause_len;
                let off = if jitter > 0 {
                    // deterministic offset in [-jitter, +jitter]
                    let h = (i * 7919 + pause_no[i] * 104_729) % (2 * jitter + 1);
                    h as isize - jitter as isize
                } else {
                    0
                };
                pause_no[i] += 1;
                early += (off < 0) as usize;
                late += (off > 0) as usize;
                resume_at[i] = (expect_at[i] as isize + off).max(step as isize + 1) as usize;
            }
        }
        step += 1;
    }
    let wall = td.elapsed().as_secs_f64();
    let t_drain = Instant::now();
    eng.model.store.drain();
    let decode_drain_s = t_drain.elapsed().as_secs_f64();
    forward_ms.sort_unstable_by(f64::total_cmp);
    let joules = match (e0, tidal_core::power::energy_j()) {
        (Some(a), Some(b)) if b >= a => Some(b - a),
        _ => None,
    };
    let st = &eng.model.stats;
    let dec = st.decode_tokens.load(Relaxed) as f64;
    let ssd = (eng.model.store.stats.bytes_read.load(Relaxed) - b0) as f64;
    let ls = eng.stats.clone();
    let per_agent: Vec<f64> = eng
        .agents
        .iter()
        .map(|g| 100.0 * g.sess.cand_refined as f64 / g.sess.cand_uses.max(1) as f64)
        .collect();
    let res = serde_json::json!({
        "family": eng.model.cfg.family, "agents": n_agents, "tokens_per_agent": tokens,
        "mode": a.s("mode", "tidal"), "budget_mb_per_token": opts.budget_bytes as f64 / 1e6, "refine_top": opts.refine_top,
        "lookahead": opts.lookahead, "kv": a.s("kv", "k8v4"), "lending": lending, "batch": batch,
        "mem_budget_gb": budget as f64 / 1e9, "cache_mb_all_active": cap0 as f64 / 1e6, "cache_mb_avg": cap_sum / cap_n.max(1.0) / 1e6,
        "prefill_tokens": ptoks, "prefill_reused_tokens": reused, "prefill_s": prefill_s, "prefill_ssd_mb": prefill_mb,
        "shared_prefix": shared_prefix, "prefix_cache": prefix_cache,
        "kv_private_mb_after_prefill": kv_private_after_prefill as f64 / 1e6,
        "kv_private_mb_end": eng.agents.iter().map(|g| g.sess.kv.bytes()).sum::<usize>() as f64 / 1e6,
        "kv_shared_pool_mb": eng.model.prefix.as_ref().map_or(0.0, |p| p.lock().bytes() as f64 / 1e6),
        "decode_tokens": dec, "decode_s": dec_s, "decode_tok_s": dec / dec_s.max(1e-9), "wall_s": wall,
        "decode_wall_tok_s": dec / wall.max(1e-9), "decode_drain_s": decode_drain_s,
        "decode_forward_calls": forward_ms.len(),
        "decode_forward_p50_ms": latency_percentile(&forward_ms, 0.50),
        "decode_forward_p95_ms": latency_percentile(&forward_ms, 0.95),
        "decode_forward_p99_ms": latency_percentile(&forward_ms, 0.99),
        "prefill_drain_s": prefill_drain_s, "ctx": ctx,
        "pause_every": pause_every, "pause_len": pause_len,
        "prefill_mode": if opts.prefill_full || opts.decode == Precision::Full { "full" } else { "decode" },
        "ssd_wall_read_mb_s": ssd / 1e6 / (wall + decode_drain_s).max(1e-9),
        "ssd_mb_per_token": ssd / 1e6 / dec.max(1.0),
        "ssd_read_mb_s": ssd / 1e6 / dec_s.max(1e-9),
        "cand_refined_pct": 100.0 * st.cand_refined.load(Relaxed) as f64 / st.cand_uses.load(Relaxed).max(1) as f64,
        "all_refined_pct": 100.0 * st.all_refined.load(Relaxed) as f64 / st.all_uses.load(Relaxed).max(1) as f64,
        "issued": st.issued.load(Relaxed), "lookahead_issued": st.lookahead_issued.load(Relaxed),
        "hot_issued": st.hot_issued.load(Relaxed), "cache_policy": a.s("cache-policy", "lru"),
        "evictions": eng.model.store.stats.evictions.load(Relaxed),
        "kv_account": a.s("kv-account", "reserve"), "kv_waits": kv_waits,
        "refused_reads": eng.model.store.stats.refused.load(Relaxed),
        "pauses": ls.pauses, "kv_spill_mb": ls.spill_bytes as f64 / 1e6, "kv_restore_mb": ls.restore_bytes as f64 / 1e6,
        "kv_spill_s": ls.spill_s, "kv_restore_s": ls.restore_s,
        "lend_min_pause": eng.lend_min_pause,
        "lend_skipped": ls.lend_skipped, "resume_wait_s": ls.resume_wait_s, "resume_wait_max_s": ls.resume_wait_max_s,
        "spill": a.s("spill", "incremental"),
        "direct_io": eng.model.store.direct, "io": eng.model.store.io_name(), "kernels": quant::simd_name(),
        "threads": rayon::current_num_threads(), "warm": a.on("warm", false),
        "gpu": gpu_info(&eng.model), "gpu_uploads": gpu_misses(&eng.model), "gpu_share": a.s("gpu-share", "1.0"),
        "npu": npu_info(&eng.model),
        "priority": priority, "fg_share": if priority { fg_share } else { 0.0 },
        "cand_refined_pct_per_agent": per_agent,
        "forced": forced.is_some(),
        "nll_per_agent": nll.iter().zip(&produced).map(|(x, &n)| x / n.max(1) as f64).collect::<Vec<_>>(),
        "tool_tokens": tool_tokens, "tool_prefills": tool_n, "tool_prefill_s": tool_s,
        "tool_prefill_ms_each": 1e3 * tool_s / tool_n.max(1) as f64,
        "tool_prefill_ssd_mb": tool_bytes as f64 / 1e6,
        "decode_only_ssd_mb_per_token": (ssd - tool_bytes as f64) / 1e6 / dec.max(1.0),
        "prefill_tail": opts.prefill_tail, "forecast_slots": opts.forecast_slots,
        "forecast_issued": st.forecast_issued.load(Relaxed),
        "restore": restore, "restore_slots": eng.restore_slots, "ws_restore_reads": ls.ws_restore_reads,
        "floor_mb": eng.model.store.pinned_bytes() as f64 / 1e6,
        "power_aware": gov.is_some(),
        "power_scale_changes": gov.as_ref().map_or(0, |g| g.changes),
        "priority_floor": opts.priority_floor,
        "pause_jitter": jitter, "pause_sync": pause_sync, "early_returns": early, "late_returns": late,
        "kv_lead": kv_lead, "kv_prefetches": ls.kv_prefetches,
        "resumes": resume_n, "resume_stall_ms_each": 1e3 * resume_s / resume_n.max(1) as f64,
        "joules": joules, "joules_per_token": joules.map(|j| j / dec.max(1.0)),
        "power_scale_last": gov.as_ref().map_or(1.0, |g| g.last.1),
    });
    println!("{}", res);
    if let Some(p) = a.get("outs") {
        std::fs::write(p, serde_json::to_string(&outs)?)?;
    }
    if a.on("show", false) {
        for (i, o) in outs.iter().enumerate() {
            eprintln!(
                "--- agent {i}: {}",
                tk.decode(o, true).map_err(|e| anyhow::anyhow!("{e}"))?
            );
        }
    }
    Ok(())
}

/// A synthetic tool result for agent `i`, about `n` tokens long (a directory listing and search
/// results, as agents get back from tools). Deterministic, so runs compare.
fn tool_output(i: usize, n: usize) -> String {
    if n == 0 {
        return String::new();
    }
    let words = [
        "src/main.rs 24 KB modified 2026-12-20",
        "README.md 8 KB modified 2026-12-21",
        "Result: The Kyoto city bus pass costs 700 yen per day and covers most temples.",
        "Result: Hash maps resize when the load factor passes 0.75, doubling the bucket array.",
        "error: test parse_orders failed: expected 3 customers, found 2 (line 41)",
        "Result: The French Revolution began in 1789 after a fiscal crisis and poor harvests.",
        "calendar: 10:00-10:30 standup with Priya; 14:00-15:00 design review",
        "Result: UDP suits position updates; TCP suits chat, where every message must arrive.",
    ];
    let mut s = String::from("Tool output:\n");
    let mut k = i;
    // about 12 tokens per line
    for _ in 0..n.div_ceil(12) {
        s.push_str(words[k % words.len()]);
        s.push('\n');
        k = k * 7 + 3;
    }
    s
}

/// Power- and heat-aware budget settings (technique 8).
fn power_cfg(a: &Args) -> Result<tidal_core::power::PowerCfg> {
    let d = tidal_core::power::PowerCfg::default();
    Ok(tidal_core::power::PowerCfg {
        battery_scale: a.n("battery-scale", d.battery_scale)?,
        temp_soft: a.n("ssd-temp-soft", d.temp_soft)?,
        temp_hard: a.n("ssd-temp-hard", d.temp_hard)?,
        min_scale: a.n("heat-min-scale", d.min_scale)?,
        hysteresis_c: a.n("ssd-temp-hysteresis", d.hysteresis_c)?,
    })
}

/// `tidal power`: print what the power- and heat-aware budget sees now.
fn cmd_power(a: &Args) -> Result<()> {
    let c = power_cfg(a)?;
    let r = tidal_core::power::read();
    println!(
        "{}",
        serde_json::json!({
            "on_battery": r.on_battery, "ssd_temp_c": r.ssd_temp_c,
            "budget_scale": tidal_core::power::scale(&r, &c),
            "battery_scale": c.battery_scale, "ssd_temp_soft": c.temp_soft, "ssd_temp_hard": c.temp_hard,
        })
    );
    Ok(())
}

/// Default spill directory: per user, so users of a shared /tmp don't collide (the engine also
/// refuses a directory that others can write to).
fn default_spill_dir() -> PathBuf {
    let user = std::env::var("USER").or_else(|_| std::env::var("USERNAME"));
    std::env::temp_dir().join(format!("tidal-spill-{}", user.unwrap_or_default()))
}

#[cfg(feature = "gpu-any")]
fn gpu_info(m: &Model) -> Option<String> {
    #[cfg(feature = "ggml-gpu")]
    if let Some(g) = &m.graph {
        return Some(g.info.clone());
    }
    m.gpu.as_ref().map(|g| g.info().to_owned())
}
#[cfg(not(feature = "gpu-any"))]
fn gpu_info(_m: &Model) -> Option<String> {
    None
}
#[cfg(feature = "gpu-any")]
fn gpu_misses(m: &Model) -> u64 {
    #[cfg(feature = "ggml-gpu")]
    if let Some(g) = &m.graph {
        return g.uploads();
    }
    m.gpu.as_ref().map_or(0, |g| g.uploads())
}
#[cfg(not(feature = "gpu-any"))]
fn gpu_misses(_m: &Model) -> u64 {
    0
}

/// The NPU's name and the share of prefill expert work it did.
#[cfg(feature = "npu")]
fn npu_info(m: &Model) -> serde_json::Value {
    match &m.npu {
        Some(n) => {
            let (npu, cpu) = (n.rows_npu.load(Relaxed), n.rows_cpu.load(Relaxed));
            serde_json::json!({ "device": n.info(), "share_of_prefill": npu as f64 / (npu + cpu).max(1) as f64,
                "stopped": n.stopped() })
        }
        None => serde_json::Value::Null,
    }
}
#[cfg(not(feature = "npu"))]
fn npu_info(_m: &Model) -> Option<String> {
    None
}
