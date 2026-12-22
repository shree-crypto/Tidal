// SPDX-License-Identifier: AGPL-3.0-only
//! tidal: command-line front end.
//!
//!   tidal pack   --src HF_DIR --out PACK_DIR [--dense bf16|q8|q4|q4k|q8_0|q6k]  (q4k/q8_0/q6k use llama.cpp ggml kernels)
//!                [--quant rtn|search] [--alpha 0.5]  (search: lower error for 4-bit and 2-bit base together)
//!   tidal run    --pack DIR --prompt TEXT [--n 64] [run options]
//!   tidal ppl    --pack DIR --text FILE [--ctx 512] [--prefix 64] [--max-tokens N] [run options]
//!   tidal logits --pack DIR --ids 1,2,3 | --text-in TEXT  --out FILE.json  [--stepwise on] [run options]
//!   tidal bench  --pack DIR [--agents 4] [--tokens 64] [--pause-every 16] [--pause-len 8] [--lending on|off] [--batch on|off] [run options]
//!                [--shared-prefix on] [--prefix-cache on] [--prefix-blocks 4096]  (agents share a system prompt; reuse its KV blocks)
//!                [--ctx 4096] [--reserve-mb 300] [--guard 0.25] [--spill-dir DIR] [--outs FILE.json] [--show on]
//!                --ctx must cover the prompt and generated tokens of each agent.
//!                decode_tok_s times model calls. decode_wall_tok_s includes scheduling and KV spill/restore.
//!                Expert read totals include background reads completed during the phase's reported drain time.
//!   tidal info   --pack DIR
//!   tidal devices --pjrt PLUGIN.so   (TPU: libtpu.so; Trainium/Inferentia: Neuron PJRT plugin)
//!   tidal devices --gpu              (GPUs that --gpu on can use; builds with --features gpu)
//!
//! run options:
//!   --mode tidal|base|full     decode precision (default tidal)
//!   --prefill full|decode      full: exact 4-bit, waits on the SSD (default); decode: same rule
//!                              as --mode, so tidal prefill never waits ("base" is an alias)
//!   --budget-mb 25             SSD MB that may be queued per decode token (tidal)
//!   --refine-top 2             refinement candidates per token per layer (tidal)
//!   --lookahead on|off         queue next-layer refinements early (default on)
//!   --cache-policy lru|mass|freq  keep refinements by recency (default), decayed gate mass, or
//!                              decayed use frequency with an admission screen (no read for an
//!                              expert colder than every cached one)
//!   --half-life H              mass: tokens (default 1024); freq: forward passes (default 16)
//!   --prefetch-hot on|off      mass/freq policy: spend leftover budget on hot experts (default on)
//!   --kv q4|f32                KV cache format (default q4)
//!   --cache-mb N               refinement cache size for run/ppl/logits (default 1024)
//!   --mem-gb G                 bench: engine RAM budget; cache = budget - dense - base - KV - reserve
//!   --readers 4                SSD reader threads
//!   --direct on|off            unbuffered SSD reads (default on)
//!   --threads N                compute threads (default: all cores)
//!   --pjrt PLUGIN.so           run dense matmuls on a PJRT accelerator (builds with --features pjrt)
//!   --gpu on|off               run experts on the GPU through Vulkan/DirectX 12/Metal (builds with
//!                              --features gpu); base planes are copied to GPU memory
//!   --gpu-slots 128            refinement planes kept on the GPU (OLMoE: about 1.5 MB each)

// the large serde_json::json! reports below need more macro recursion than the default 128
#![recursion_limit = "256"]

use tidal_core::{kv, model, pack, quant, sched};

use anyhow::{bail, Context, Result};
use kv::KvMode;
use model::{argmax, logprob, Model, Precision, RunOpts};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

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
    let prefill_full = match a.s("prefill", "full").as_str() {
        "full" => true,
        "decode" | "base" => false,
        o => bail!("--prefill {o}: use full or decode"),
    };
    Ok(RunOpts {
        decode,
        prefill_full,
        refine_top: a.n("refine-top", 2usize)?,
        budget_bytes: (a.n("budget-mb", 25.0f64)? * 1e6) as usize,
        lookahead: a.on("lookahead", true),
        prefetch_hot: a.on("prefetch-hot", true),
    })
}

fn kv_mode(a: &Args) -> Result<KvMode> {
    KvMode::parse(&a.s("kv", "q4")).context("--kv must be q4 or f32")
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
    let mut m = Model::load(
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
    if a.on("gpu", false) {
        #[cfg(feature = "gpu")]
        eprintln!("gpu: {}", m.enable_gpu(a.n("gpu-slots", 128usize)?)?);
        #[cfg(not(feature = "gpu"))]
        bail!("--gpu on: this build has no GPU support (build with --features gpu)");
    }
    if let Some(p) = a.get("pjrt") {
        #[cfg(all(feature = "pjrt", target_os = "linux"))]
        eprintln!("accelerator: {}", tidal_core::pjrt::attach(&mut m, p)?);
        #[cfg(not(all(feature = "pjrt", target_os = "linux")))]
        bail!("--pjrt {p}: this build has no accelerator plugins (build with --features pjrt on Linux)");
    }
    eprintln!(
        "loaded {} ({} layers, {} experts, top-{}): dense {:.2} GB, base planes {:.2} GB in RAM, low planes {:.2} GB on SSD (reader: {}, direct I/O: {}), kernels: {}",
        m.cfg.family,
        m.cfg.layers,
        m.cfg.experts,
        m.cfg.top_k,
        m.dense_bytes() as f64 / 1e9,
        m.store.base_bytes_total() as f64 / 1e9,
        (m.cfg.layers * m.cfg.experts * m.store.low_rec) as f64 / 1e9,
        m.store.io_name(),
        m.store.direct,
        quant::simd_name()
    );
    Ok(m)
}

fn tokenizer(pack: &Path) -> Result<tokenizers::Tokenizer> {
    tokenizers::Tokenizer::from_file(pack.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("tokenizer: {e}"))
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
            let opts = pack::PackOpts {
                dense: dt,
                quant,
                alpha: a.n("alpha", 0.5f32)?,
            };
            pack::pack_with(Path::new(&a.req("src")?), Path::new(&a.req("out")?), &opts)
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
        "run" => cmd_run(&a),
        "ppl" => cmd_ppl(&a),
        "logits" => cmd_logits(&a),
        "bench" => cmd_bench(&a),
        "devices" => cmd_devices(&a),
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

fn cmd_run(a: &Args) -> Result<()> {
    let m = load_model(a)?;
    let opts = run_opts(a)?;
    let tk = tokenizer(Path::new(&a.req("pack")?))?;
    let ids = encode(&tk, &a.req("prompt")?)?;
    anyhow::ensure!(!ids.is_empty(), "no input tokens");
    let n: usize = a.n("n", 64)?;
    let mut s = m.new_session(kv_mode(a)?);
    let t0 = Instant::now();
    let mut logits = m.prefill(&mut s, &ids, &opts, false);
    let tp = t0.elapsed().as_secs_f64();
    let b0 = m.store.stats.bytes_read.load(Relaxed);
    let mut out = Vec::new();
    let t1 = Instant::now();
    for _ in 0..n {
        let t = argmax(&logits);
        if m.cfg.eos.contains(&t) {
            break;
        }
        out.push(t);
        logits = m.forward(&mut s, &[t], &opts, false);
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
    Ok(())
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
    for chunk in ids.chunks(ctx) {
        if chunk.len() <= prefix + 1 {
            continue;
        }
        let mut s = m.new_session(kv);
        let pb = m.store.stats.bytes_read.load(Relaxed);
        let mut logits = m.prefill(&mut s, &chunk[..prefix], &opts, false);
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
        "kv": a.s("kv", "q4"), "lookahead": opts.lookahead, "cache_mb": a.n("cache-mb", 1024.0f64)?,
        "tokens_scored": cnt, "ppl": ppl, "top1_acc": agree_n as f64 / cnt.max(1) as f64,
        "cand_refined_pct": 100.0 * st.cand_refined.load(Relaxed) as f64 / st.cand_uses.load(Relaxed).max(1) as f64,
        "all_refined_pct": 100.0 * st.all_refined.load(Relaxed) as f64 / st.all_uses.load(Relaxed).max(1) as f64,
        "decode_ssd_mb_per_token": dec_bytes / 1e6 / dec_tokens.max(1) as f64,
        "decode_tok_s": dec_tokens as f64 / dec_s.max(1e-9),
        "seconds": t0.elapsed().as_secs_f64(),
    });
    println!("{}", res);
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
        #[cfg(feature = "gpu")]
        {
            let list = tidal_core::gpu::adapters();
            if list.is_empty() {
                bail!("no GPU found (a Vulkan, DirectX 12 or Metal driver is needed)");
            }
            for d in list {
                println!("{d}");
            }
            return Ok(());
        }
        #[cfg(not(feature = "gpu"))]
        bail!("this build has no GPU support (build with --features gpu)");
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

fn latency_percentile(sorted_ms: &[f64], quantile: f64) -> Option<f64> {
    let end = sorted_ms.len().checked_sub(1)?;
    let rank = quantile * end as f64;
    let low = rank.floor() as usize;
    let high = rank.ceil() as usize;
    Some(sorted_ms[low] + (sorted_ms[high] - sorted_ms[low]) * rank.fract())
}

fn cmd_bench(a: &Args) -> Result<()> {
    let mut m = load_model(a)?;
    let prefix_cache = a.on("prefix-cache", false);
    let shared_prefix = a.on("shared-prefix", false);
    if prefix_cache {
        m.enable_prefix_cache(kv_mode(a)?, a.n("prefix-blocks", 4096usize)?);
    }
    let opts = run_opts(a)?;
    let pack = PathBuf::from(a.req("pack")?);
    let tk = tokenizer(&pack)?;
    let n_agents: usize = a.n("agents", 4)?;
    let tokens: usize = a.n("tokens", 64)?;
    let pause_every: usize = a.n("pause-every", 16)?;
    let pause_len: usize = a.n("pause-len", 8)?;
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
                context <= m.cfg.max_ctx,
                "agent {i} needs {context} context tokens, exceeding model limit {}",
                m.cfg.max_ctx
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
    // Time prompt forward passes and prefix reuse. Wait for speculative reads before
    // taking the prefill I/O snapshot, and report the wait separately.
    let prefill_start_bytes = eng.model.store.stats.bytes_read.load(Relaxed);
    let ptoks: usize = prompts.iter().map(Vec::len).sum();
    let mut last = Vec::with_capacity(n_agents);
    let mut reused = 0;
    let tp = Instant::now();
    for (agent, ids) in eng.agents.iter_mut().zip(&prompts) {
        let sess = &mut agent.sess;
        let r = eng.model.reuse_prefix(sess, ids);
        reused += r;
        last.push(eng.model.prefill(sess, &ids[r..], &opts, false));
    }
    let prefill_s = tp.elapsed().as_secs_f64();
    let t_drain = Instant::now();
    eng.model.store.drain();
    let prefill_drain_s = t_drain.elapsed().as_secs_f64();
    let kv_private_after_prefill: usize = eng.agents.iter().map(|g| g.sess.kv.bytes()).sum();
    let b0 = eng.model.store.stats.bytes_read.load(Relaxed);
    let prefill_mb = (b0 - prefill_start_bytes) as f64 / 1e6;
    eng.model.stats.reset();
    let mut produced = vec![0usize; n_agents];
    let mut resume_at = vec![0usize; n_agents];
    let mut step = 0usize;
    let mut cap_sum = 0f64;
    let mut cap_n = 0f64;
    let mut forward_ms = Vec::new();
    let mut outs: Vec<Vec<u32>> = vec![Vec::new(); n_agents];
    let batch = a.on("batch", false);
    let td = Instant::now();
    while produced.iter().any(|&p| p < tokens) {
        // resume agents whose pause is over
        for (i, &at) in resume_at.iter().enumerate() {
            if eng.agents[i].paused && step >= at {
                eng.resume(i)?;
            }
        }
        let active: Vec<usize> = (0..n_agents)
            .filter(|&i| !eng.agents[i].paused && produced[i] < tokens)
            .collect();
        if batch && !active.is_empty() {
            // one forward pass for every active agent (continuous batching)
            let toks: Vec<(usize, u32)> = active
                .iter()
                .enumerate()
                .map(|(k, &i)| (k, argmax(&last[i])))
                .collect();
            let model = &eng.model;
            let mut sess: Vec<&mut model::Session> = eng
                .agents
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| active.contains(i))
                .map(|(_, a)| &mut a.sess)
                .collect();
            let ts = Instant::now();
            let out = model.forward_batch(&mut sess, &toks, &opts, false);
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
                let t = argmax(&last[i]);
                outs[i].push(t);
                let ts = Instant::now();
                let sess = &mut eng.agents[i].sess;
                last[i] = eng.model.forward(sess, &[t], &opts, false);
                forward_ms.push(ts.elapsed().as_secs_f64() * 1000.0);
                produced[i] += 1;
                cap_sum += eng.model.store.capacity() as f64;
                cap_n += 1.0;
            }
        }
        // agents pause at staggered points to mimic tool calls
        for &i in &active {
            if pause_every > 0
                && pause_len > 0
                && (produced[i] + i * pause_every / n_agents.max(1)).is_multiple_of(pause_every)
                && produced[i] < tokens
            {
                eng.pause(i)?;
                resume_at[i] = step + pause_len;
            }
        }
        step += 1;
    }
    let wall = td.elapsed().as_secs_f64();
    let t_drain = Instant::now();
    eng.model.store.drain();
    let decode_drain_s = t_drain.elapsed().as_secs_f64();
    let st = &eng.model.stats;
    let dec = st.decode_tokens.load(Relaxed) as f64;
    let ssd = (eng.model.store.stats.bytes_read.load(Relaxed) - b0) as f64;
    let dec_s = forward_ms.iter().sum::<f64>() / 1000.0;
    forward_ms.sort_unstable_by(f64::total_cmp);
    let ls = eng.stats.clone();
    let res = serde_json::json!({
        "family": eng.model.cfg.family, "agents": n_agents, "tokens_per_agent": tokens, "ctx": ctx,
        "pause_every": pause_every, "pause_len": pause_len,
        "mode": a.s("mode", "tidal"), "budget_mb_per_token": opts.budget_bytes as f64 / 1e6, "refine_top": opts.refine_top,
        "lookahead": opts.lookahead, "kv": a.s("kv", "q4"), "lending": lending, "batch": batch,
        "mem_budget_gb": budget as f64 / 1e9, "cache_mb_all_active": cap0 as f64 / 1e6, "cache_mb_avg": cap_sum / cap_n.max(1.0) / 1e6,
        "prefill_mode": if opts.prefill_full || opts.decode == Precision::Full { "full" } else { "decode" },
        "prefill_tokens": ptoks, "prefill_reused_tokens": reused, "prefill_s": prefill_s,
        "prefill_drain_s": prefill_drain_s, "prefill_ssd_mb": prefill_mb,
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
        "ssd_mb_per_token": ssd / 1e6 / dec.max(1.0),
        "ssd_read_mb_s": ssd / 1e6 / dec_s.max(1e-9),
        "ssd_wall_read_mb_s": ssd / 1e6 / (wall + decode_drain_s).max(1e-9),
        "cand_refined_pct": 100.0 * st.cand_refined.load(Relaxed) as f64 / st.cand_uses.load(Relaxed).max(1) as f64,
        "all_refined_pct": 100.0 * st.all_refined.load(Relaxed) as f64 / st.all_uses.load(Relaxed).max(1) as f64,
        "issued": st.issued.load(Relaxed), "lookahead_issued": st.lookahead_issued.load(Relaxed),
        "hot_issued": st.hot_issued.load(Relaxed), "cache_policy": a.s("cache-policy", "lru"),
        "evictions": eng.model.store.stats.evictions.load(Relaxed),
        "refused_reads": eng.model.store.stats.refused.load(Relaxed),
        "pauses": ls.pauses, "kv_spill_mb": ls.spill_bytes as f64 / 1e6, "kv_restore_mb": ls.restore_bytes as f64 / 1e6,
        "kv_spill_s": ls.spill_s, "kv_restore_s": ls.restore_s,
        "direct_io": eng.model.store.direct, "io": eng.model.store.io_name(), "kernels": quant::simd_name(),
        "threads": rayon::current_num_threads(),
        "gpu": gpu_info(&eng.model), "gpu_slot_misses": gpu_misses(&eng.model),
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

/// Default spill directory: per user, so users of a shared /tmp don't collide (the engine also
/// refuses a directory that others can write to).
fn default_spill_dir() -> PathBuf {
    let user = std::env::var("USER").or_else(|_| std::env::var("USERNAME"));
    std::env::temp_dir().join(format!("tidal-spill-{}", user.unwrap_or_default()))
}

#[cfg(feature = "gpu")]
fn gpu_info(m: &Model) -> Option<String> {
    m.gpu.as_ref().map(|g| g.info.clone())
}
#[cfg(not(feature = "gpu"))]
fn gpu_info(_m: &Model) -> Option<String> {
    None
}
#[cfg(feature = "gpu")]
fn gpu_misses(m: &Model) -> u64 {
    m.gpu.as_ref().map_or(0, |g| g.slot_misses.load(Relaxed))
}
#[cfg(not(feature = "gpu"))]
fn gpu_misses(_m: &Model) -> u64 {
    0
}
