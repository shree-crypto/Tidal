// SPDX-License-Identifier: AGPL-3.0-only
//! Pack a Hugging Face checkpoint (safetensors) into the Tidal layout.
//!
//! Output directory:
//!   tidal.json      metadata (model config, dense tensor index, expert record sizes)
//!   dense.bin       attention, embeddings, lm_head (bf16, Q8, nested 4-bit or ggml blocks; see
//!                   [`DType`]); norms and routers f32
//!   base.bin        per (layer, expert): base planes of gate, up, down  (pinned in RAM at run time)
//!   base.panels.bin  written by the engine when it first runs with `--base ssd`
//!   low.bin         per (layer, expert): low planes of gate, up, down, padded to 4096 (read from SSD)
//!   tokenizer.json  copied from the checkpoint (with tokenizer_config.json and
//!                   chat_template.jinja, if present)

use crate::config::ModelConfig;
use crate::dio::align_up;
use crate::quant;
use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};

/// Storage type of a dense tensor in `dense.bin`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum DType {
    /// f32, little-endian (norms and routers).
    F32,
    /// bf16 bits, little-endian (exact for bf16 checkpoints).
    Bf16,
    /// Per 64 weights: f16 scale and 64 x i8 (66 bytes).
    Q8,
    /// nested 4-bit (base planes then low planes), both kept in RAM
    Q4,
    /// llama.cpp/ggml block formats (see ggml.rs)
    GgQ8_0,
    /// ggml Q4_K; the embedding and `lm_head` are stored as Q6_K instead.
    GgQ4K,
    /// ggml Q6_K.
    GgQ6K,
}

impl DType {
    /// The ggml block type, for the `Gg*` variants.
    pub fn ggml(self) -> Option<crate::ggml::GgType> {
        use crate::ggml::GgType;
        match self {
            DType::GgQ8_0 => Some(GgType::Q8_0),
            DType::GgQ4K => Some(GgType::Q4K),
            DType::GgQ6K => Some(GgType::Q6K),
            _ => None,
        }
    }
    /// Embedding and output matrices get more bits in the 4-bit ggml mode, as llama.cpp does.
    fn edge(self) -> DType {
        if self == DType::GgQ4K {
            DType::GgQ6K
        } else {
            self
        }
    }
}

/// Where one dense tensor sits in `dense.bin`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensorRec {
    /// Byte offset in `dense.bin` (64-byte aligned).
    pub offset: usize,
    /// Size in bytes.
    pub bytes: usize,
    /// Rows (1 for a vector).
    pub rows: usize,
    /// Columns (the length for a vector).
    pub cols: usize,
    /// Storage type.
    pub dtype: DType,
}

/// Contents of `tidal.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PackMeta {
    /// Format tag, `tidal-pack-v1`.
    pub format: String,
    /// Model hyperparameters.
    pub config: ModelConfig,
    /// Storage type requested for dense matrices (with `GgQ4K`, embedding and head are Q6_K).
    pub dense_dtype: DType,
    /// Dense tensor index by name (`embed`, `l{L}.q_proj`, `l{L}.router`, `norm`, ...).
    pub dense: BTreeMap<String, TensorRec>,
    /// Size of `dense.bin` in bytes.
    pub dense_bytes: usize,
    /// bytes of base planes per (layer, expert)
    pub base_rec: usize,
    /// payload bytes of low planes per (layer, expert)
    pub low_payload: usize,
    /// on-disk stride of a low record (payload padded to 4096)
    pub low_rec: usize,
    /// Checkpoint directory the pack was made from.
    pub source: String,
    /// how expert group scales were chosen
    #[serde(default)]
    pub quant: quant::QuantMethod,
    /// channel bundles per expert (see [`crate::bundles`]); 0: low records are row-major
    #[serde(default)]
    pub bundles: usize,
}

/// Packing options.
#[derive(Clone, Debug)]
pub struct PackOpts {
    /// Storage type for dense matrices (norms and routers are always f32).
    pub dense: DType,
    /// How expert group scales are chosen.
    pub quant: quant::QuantMethod,
    /// weight of the 4-bit error against the base-plane error in `QuantMethod::Search`
    pub alpha: f32,
    /// store low records as this many channel bundles (0: row-major, as before)
    pub bundles: usize,
    /// per-expert channel order applied before quantisation (from `tidal bundle-order`), most
    /// important channel first; `None` keeps the checkpoint's order
    pub channel_order: Option<Vec<Vec<u16>>>,
}

/// The only pack format this build reads and writes.
pub const FORMAT: &str = "tidal-pack-v1";

impl PackMeta {
    /// Read `tidal.json` from a pack directory.
    pub fn load(dir: &Path) -> Result<Self> {
        let s = std::fs::read_to_string(dir.join("tidal.json")).with_context(|| {
            format!("read {}/tidal.json (is this a Tidal pack?)", dir.display())
        })?;
        let meta: Self = serde_json::from_str(&s)
            .with_context(|| format!("parse {}/tidal.json", dir.display()))?;
        if meta.format != FORMAT {
            bail!(
                "{}: pack format {:?}, this build reads {FORMAT:?}; repack with `tidal pack`",
                dir.display(),
                meta.format
            );
        }
        meta.validate()
            .with_context(|| format!("{}/tidal.json", dir.display()))?;
        Ok(meta)
    }

    /// Check every size, offset and record against the model config before anything is
    /// allocated or read. A pack may come from anywhere, and the loader builds typed slices from
    /// these numbers, so a bad value must be an error here and not undefined behaviour later.
    pub fn validate(&self) -> Result<()> {
        let c = &self.config;
        let pos = [
            ("vocab", c.vocab),
            ("hidden", c.hidden),
            ("layers", c.layers),
            ("heads", c.heads),
            ("kv_heads", c.kv_heads),
            ("head_dim", c.head_dim),
            ("experts", c.experts),
            ("top_k", c.top_k),
            ("inter", c.inter),
        ];
        for (k, v) in pos {
            if v == 0 {
                bail!("config: {k} is 0");
            }
        }
        if c.top_k > c.experts {
            bail!("config: top_k {} exceeds experts {}", c.top_k, c.experts);
        }
        if !c.hidden.is_multiple_of(quant::G) || !c.inter.is_multiple_of(quant::G) {
            bail!("config: hidden and inter must be multiples of {}", quant::G);
        }
        if !c.heads.is_multiple_of(c.kv_heads) || !c.head_dim.is_multiple_of(crate::kv::KG) {
            bail!(
                "config: heads must be a multiple of kv_heads, head_dim of {}",
                crate::kv::KG
            );
        }
        // the expert records follow from the config; the packer writes exactly these sizes
        let [.., down] = expert_mats(c.hidden, c.inter);
        let (base_rec, low_payload) = (down.base.end, down.low.end);
        let low_rec = if self.bundles == 0 {
            align_up(low_payload)
        } else {
            crate::bundles::Layout::new(c, self.bundles)?.record()
        };
        if self.base_rec != base_rec || self.low_payload != low_payload || self.low_rec != low_rec {
            bail!("expert record sizes do not match the model config");
        }
        c.layers
            .checked_mul(c.experts)
            .and_then(|n| n.checked_mul(base_rec.max(self.low_rec)))
            .context("expert data size overflows")?;
        if self.dense_bytes > isize::MAX as usize / 2 {
            bail!("dense_bytes {} is too large", self.dense_bytes);
        }
        for (name, r) in &self.dense {
            let bad = |why: &str| anyhow::anyhow!("dense tensor {name}: {why}");
            if r.rows == 0 || r.cols == 0 {
                return Err(bad("zero rows or columns"));
            }
            if !r.offset.is_multiple_of(64) {
                return Err(bad("offset is not 64-byte aligned"));
            }
            match r.offset.checked_add(r.bytes) {
                Some(end) if end <= self.dense_bytes => {}
                _ => return Err(bad("extends past the end of dense.bin")),
            }
            let want = expected_bytes(r.dtype, r.rows, r.cols)
                .ok_or_else(|| bad("columns do not fit the storage type's block size"))?;
            if r.bytes != want {
                return Err(bad(&format!("{} bytes, expected {want}", r.bytes)));
            }
        }
        Ok(())
    }
}

/// One matrix of an expert, and where its planes are in the expert's base and low records.
#[derive(Clone, Debug)]
pub struct ExpertMat {
    pub rows: usize,
    pub cols: usize,
    /// Byte range in a base record.
    pub base: Range<usize>,
    /// Byte range in a row-major low record.
    pub low: Range<usize>,
}

impl ExpertMat {
    /// This matrix's base planes in the expert's base record `rec`.
    pub fn base_in<'a>(&self, rec: &'a [u8]) -> &'a [u8] {
        &rec[self.base.clone()]
    }
    /// This matrix's low planes in the expert's low record `rec`.
    pub fn low_in<'a>(&self, rec: &'a [u8]) -> &'a [u8] {
        &rec[self.low.clone()]
    }
}

/// The matrices of an expert, in the order its records hold them: gate, up, down. Whoever reads
/// or writes expert records takes shapes, offsets and sizes from here. The records end where
/// down does.
pub fn expert_mats(hidden: usize, inter: usize) -> [ExpertMat; 3] {
    let (mut b, mut l) = (0, 0);
    [(inter, hidden), (inter, hidden), (hidden, inter)].map(|(rows, cols)| {
        let (b0, l0) = (b, l);
        b += quant::base_bytes(rows, cols);
        l += quant::low_bytes(rows, cols);
        ExpertMat {
            rows,
            cols,
            base: b0..b,
            low: l0..l,
        }
    })
}

/// Bytes of a `[rows, cols]` dense tensor stored as `dt`, or None if `cols` doesn't fit the
/// format's block size or the size overflows. Matches what [`put_matrix`] writes.
fn expected_bytes(dt: DType, rows: usize, cols: usize) -> Option<usize> {
    let blocks = |b: usize, per: usize| {
        if !cols.is_multiple_of(b) {
            return None;
        }
        rows.checked_mul(cols / b)?.checked_mul(per)
    };
    match dt {
        DType::F32 => rows.checked_mul(cols)?.checked_mul(4),
        DType::Bf16 => rows.checked_mul(cols)?.checked_mul(2),
        DType::Q8 => blocks(quant::G, quant::Q8_GROUP),
        DType::Q4 => blocks(quant::G, quant::BASE_GROUP + quant::LOW_GROUP),
        // ggml block sizes: Q8_0 32 weights in 34 bytes, Q4_K 256 in 144, Q6_K 256 in 210
        DType::GgQ8_0 => blocks(32, 34),
        DType::GgQ4K => blocks(256, 144),
        DType::GgQ6K => blocks(256, 210),
    }
}

/// An FP8 E4M3 ("fn": no infinities) code as f32: 4 exponent bits with bias 7, 3 mantissa bits.
fn e4m3(b: u8) -> f32 {
    let (e, m) = (((b >> 3) & 0xf) as i32, (b & 7) as f32);
    if e == 15 && b & 7 == 7 {
        return f32::NAN;
    }
    let v = if e == 0 {
        m / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e - 7)
    };
    if b & 0x80 != 0 {
        -v
    } else {
        v
    }
}

/// FP8 checkpoints (Qwen's "-FP8" releases) scale each 128 x 128 block of a matrix by one
/// factor, kept beside it as `NAME_scale_inv`.
const FP8_BLOCK: usize = 128;

/// All shards of a safetensors checkpoint, memory-mapped.
pub struct Checkpoint {
    maps: Vec<Mmap>,
    index: HashMap<String, usize>,
}

impl Checkpoint {
    /// Memory-map every `.safetensors` file in `dir`.
    pub fn open(dir: &Path) -> Result<Self> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().map(|x| x == "safetensors").unwrap_or(false))
            .collect();
        files.sort();
        if files.is_empty() {
            bail!("no .safetensors files in {}", dir.display());
        }
        let mut maps = Vec::new();
        let mut index = HashMap::new();
        for (i, f) in files.iter().enumerate() {
            let file = File::open(f).with_context(|| format!("open {}", f.display()))?;
            // SAFETY: the map is read-only; like every mmap user we assume the checkpoint is not
            // modified or truncated while packing.
            let m = unsafe { Mmap::map(&file).with_context(|| format!("map {}", f.display()))? };
            {
                let st = SafeTensors::deserialize(&m)
                    .with_context(|| format!("parse {}", f.display()))?;
                for name in st.names() {
                    index.insert(name.to_string(), i);
                }
            }
            maps.push(m);
        }
        Ok(Self { maps, index })
    }

    /// True if any shard holds `name`.
    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn view(&self, name: &str) -> Result<(Dtype, Vec<usize>, &[u8])> {
        let i = *self
            .index
            .get(name)
            .with_context(|| format!("tensor {name} not in checkpoint"))?;
        let st = SafeTensors::deserialize(&self.maps[i])?;
        let t = st.tensor(name)?;
        let shape = t.shape().to_vec();
        let dt = t.dtype();
        Ok((dt, shape, t.data()))
    }

    /// A tensor widened to f32 (from f32, bf16, f16, or FP8 E4M3 with block scales), with its
    /// shape.
    pub fn f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let (dt, shape, d) = self.view(name)?;
        let v: Vec<f32> = match dt {
            Dtype::F8_E4M3 => {
                let [rows, cols] = shape[..] else {
                    bail!("{name}: an FP8 tensor of shape {shape:?}, expected a matrix");
                };
                let sn = format!("{name}_scale_inv");
                let (scale, ss) = self
                    .f32(&sn)
                    .with_context(|| format!("{name}: FP8 without its block scales"))?;
                let sc = cols.div_ceil(FP8_BLOCK);
                ensure!(
                    ss == [rows.div_ceil(FP8_BLOCK), sc],
                    "{sn}: shape {ss:?} for a {rows} x {cols} matrix in {FP8_BLOCK}-wide blocks"
                );
                d.iter()
                    .enumerate()
                    .map(|(i, &b)| {
                        let (r, c) = (i / cols, i % cols);
                        e4m3(b) * scale[(r / FP8_BLOCK) * sc + c / FP8_BLOCK]
                    })
                    .collect()
            }
            Dtype::F32 => d
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            Dtype::BF16 => d
                .chunks_exact(2)
                .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            Dtype::F16 => d
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            other => bail!("tensor {name}: unsupported dtype {other:?}"),
        };
        Ok((v, shape))
    }

    /// Slice `i` along the first dimension of a tensor, widened to f32, with the slice's shape
    /// (for experts stored together in one tensor, `[experts, ..]`).
    pub fn f32_slice(&self, name: &str, i: usize) -> Result<(Vec<f32>, Vec<usize>)> {
        let (dt, shape, d) = self.view(name)?;
        let (&n, rest) = shape
            .split_first()
            .with_context(|| format!("{name}: a scalar"))?;
        ensure!(i < n, "{name}: slice {i} of {n}");
        let len: usize = rest.iter().product();
        let es = match dt {
            Dtype::F32 => 4,
            Dtype::BF16 | Dtype::F16 => 2,
            other => bail!("tensor {name}: unsupported dtype {other:?}"),
        };
        let d = &d[i * len * es..(i + 1) * len * es];
        let v = match dt {
            Dtype::F32 => d
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            Dtype::BF16 => d
                .chunks_exact(2)
                .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            _ => d
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
        };
        Ok((v, rest.to_vec()))
    }

    /// A tensor as raw bf16 bits (converted if stored in another float type), with its shape.
    pub fn bf16_bits(&self, name: &str) -> Result<(Vec<u16>, Vec<usize>)> {
        let (dt, shape, d) = self.view(name)?;
        if dt == Dtype::BF16 {
            return Ok((
                d.chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect(),
                shape,
            ));
        }
        let (v, shape) = self.f32(name)?;
        Ok((
            v.iter()
                .map(|x| half::bf16::from_f32(*x).to_bits())
                .collect(),
            shape,
        ))
    }
}

struct DenseWriter {
    w: BufWriter<File>,
    pos: usize,
    recs: BTreeMap<String, TensorRec>,
}

impl DenseWriter {
    fn put(
        &mut self,
        name: &str,
        bytes: &[u8],
        rows: usize,
        cols: usize,
        dtype: DType,
    ) -> Result<()> {
        let pad = align_up_64(self.pos) - self.pos;
        self.w.write_all(&vec![0u8; pad])?;
        self.pos += pad;
        self.recs.insert(
            name.to_string(),
            TensorRec {
                offset: self.pos,
                bytes: bytes.len(),
                rows,
                cols,
                dtype,
            },
        );
        self.w.write_all(bytes)?;
        self.pos += bytes.len();
        Ok(())
    }
}
/// Dense tensors start at 64-byte offsets so the loader can view them as u16/f32 slices and the
/// SIMD loads stay within one cache line per group.
fn align_up_64(n: usize) -> usize {
    n.div_ceil(64) * 64
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Rows and columns of a 2-D tensor.
fn dims2(name: &str, shape: &[usize]) -> Result<(usize, usize)> {
    match shape {
        [r, c] => Ok((*r, *c)),
        _ => bail!("tensor {name}: expected a matrix, got shape {shape:?}"),
    }
}

/// Copy checkpoint tensor `src` into `dense.bin` as `dst`, converted to `dtype`.
fn put_matrix(
    dw: &mut DenseWriter,
    ck: &Checkpoint,
    src: &str,
    dst: &str,
    dtype: DType,
) -> Result<()> {
    let (v, shape) = ck.f32(src)?;
    let (rows, cols) = match shape[..] {
        [c] => (1, c),
        _ if dtype == DType::F32 => (shape[0], shape[1..].iter().product()),
        _ => dims2(src, &shape)?,
    };
    put_values(dw, &v, rows, cols, dst, dtype)
}

/// Write `[rows, cols]` values into `dense.bin` as `dst`, converted to `dtype`.
fn put_values(
    dw: &mut DenseWriter,
    v: &[f32],
    rows: usize,
    cols: usize,
    dst: &str,
    dtype: DType,
) -> Result<()> {
    match dtype {
        DType::Bf16 => {
            let bytes: Vec<u8> = v
                .iter()
                .flat_map(|x| half::bf16::from_f32(*x).to_le_bytes())
                .collect();
            dw.put(dst, &bytes, rows, cols, DType::Bf16)
        }
        DType::Q8 => {
            let mut out = vec![0u8; quant::q8_bytes(rows, cols)];
            let bpr = (cols / quant::G) * quant::Q8_GROUP;
            out.par_chunks_mut(bpr)
                .enumerate()
                .for_each(|(r, o)| quant::quantize_row_q8(&v[r * cols..(r + 1) * cols], o));
            dw.put(dst, &out, rows, cols, DType::Q8)
        }
        DType::Q4 => {
            let (mut b, l) = quant::quantize_matrix_nested(v, rows, cols);
            b.extend_from_slice(&l);
            dw.put(dst, &b, rows, cols, DType::Q4)
        }
        DType::GgQ8_0 | DType::GgQ4K | DType::GgQ6K => {
            let gt = dtype.ggml().expect("Gg* dtypes map to a ggml type");
            if !cols.is_multiple_of(gt.block()) {
                bail!(
                    "tensor {dst}: {cols} columns is not a multiple of {} (the ggml {gt:?} block size)",
                    gt.block()
                );
            }
            let q = crate::ggml::quantize(gt, v, rows, cols);
            dw.put(dst, &q, rows, cols, dtype)
        }
        DType::F32 => dw.put(dst, &f32_bytes(v), rows, cols, DType::F32),
    }
}

/// Qwen3.5/3.6-MoE's dense tensors. The norms other than linear attention's store `1 + w`, as
/// the model applies them; linear attention's value heads are reordered from grouped by key
/// head to tiled (head `j` uses key head `j % k_heads`), as ggml's delta-net op broadcasts, and
/// `A_log` becomes `-exp(A_log)` (llama.cpp's converter does the same).
fn pack_dense_qwen3_5(
    dw: &mut DenseWriter,
    ck: &Checkpoint,
    cfg: &ModelConfig,
    dt: DType,
) -> Result<()> {
    let pf = cfg.prefix();
    let lin = cfg.linear.context("linear attention sizes")?;
    let (kh, vh, hd) = (lin.k_heads, lin.v_heads, lin.head_dim);
    // new index of grouped value head g: (g % per_k) * kh + g / per_k
    let per_k = vh / kh;
    let tiled = |g: usize| (g % per_k) * kh + g / per_k;
    // rows [first, first + vh * unit) of an [n, cols] matrix, value head by value head
    let reorder_rows = |v: &mut [f32], cols: usize, first: usize, unit: usize| {
        let old = v[first * cols..(first + vh * unit) * cols].to_vec();
        for g in 0..vh {
            let (src, dst) = (g * unit * cols, tiled(g) * unit * cols);
            v[first * cols + dst..first * cols + dst + unit * cols]
                .copy_from_slice(&old[src..src + unit * cols]);
        }
    };
    let plus_one = |dw: &mut DenseWriter, src: &str, dst: &str| -> Result<()> {
        let (mut v, _) = ck.f32(src)?;
        v.iter_mut().for_each(|x| *x += 1.0);
        let n = v.len();
        put_values(dw, &v, 1, n, dst, DType::F32)
    };
    put_matrix(
        dw,
        ck,
        &format!("{pf}embed_tokens.weight"),
        "embed",
        dt.edge(),
    )?;
    for l in 0..cfg.layers {
        let p = format!("{pf}layers.{l}");
        plus_one(
            dw,
            &format!("{p}.input_layernorm.weight"),
            &format!("l{l}.attn_norm"),
        )?;
        plus_one(
            dw,
            &format!("{p}.post_attention_layernorm.weight"),
            &format!("l{l}.ffn_norm"),
        )?;
        put_matrix(
            dw,
            ck,
            &cfg.router_name(l),
            &format!("l{l}.router"),
            DType::F32,
        )?;
        if cfg.is_linear(l) {
            let a = format!("{p}.linear_attn");
            let h = cfg.hidden;
            let qk = 2 * kh * hd;
            let (mut v, _) = ck.f32(&format!("{a}.in_proj_qkv.weight"))?;
            reorder_rows(&mut v, h, qk, hd);
            put_values(dw, &v, lin.conv_dim(), h, &format!("l{l}.lin_qkv"), dt)?;
            let (mut v, _) = ck.f32(&format!("{a}.in_proj_z.weight"))?;
            reorder_rows(&mut v, h, 0, hd);
            put_values(dw, &v, lin.v_dim(), h, &format!("l{l}.lin_z"), dt)?;
            for (src, dst) in [("in_proj_b", "lin_b"), ("in_proj_a", "lin_a")] {
                let (mut v, _) = ck.f32(&format!("{a}.{src}.weight"))?;
                reorder_rows(&mut v, h, 0, 1);
                put_values(dw, &v, vh, h, &format!("l{l}.{dst}"), dt)?;
            }
            let (mut v, shape) = ck.f32(&format!("{a}.conv1d.weight"))?;
            ensure!(
                shape.iter().product::<usize>() == lin.conv_dim() * lin.conv,
                "{a}.conv1d: shape {shape:?}"
            );
            reorder_rows(&mut v, lin.conv, qk, hd);
            put_values(
                dw,
                &v,
                lin.conv_dim(),
                lin.conv,
                &format!("l{l}.lin_conv"),
                DType::F32,
            )?;
            let (mut v, _) = ck.f32(&format!("{a}.dt_bias"))?;
            reorder_rows(&mut v, 1, 0, 1);
            put_values(dw, &v, 1, vh, &format!("l{l}.lin_dt"), DType::F32)?;
            let (mut v, _) = ck.f32(&format!("{a}.A_log"))?;
            reorder_rows(&mut v, 1, 0, 1);
            v.iter_mut().for_each(|x| *x = -x.exp());
            put_values(dw, &v, 1, vh, &format!("l{l}.lin_ssm_a"), DType::F32)?;
            put_matrix(
                dw,
                ck,
                &format!("{a}.norm.weight"),
                &format!("l{l}.lin_norm"),
                DType::F32,
            )?;
            // the output projection's columns are the value heads
            let (v, _) = ck.f32(&format!("{a}.out_proj.weight"))?;
            let vd = lin.v_dim();
            let mut t = vec![0f32; v.len()];
            for r in 0..h {
                for g in 0..vh {
                    let (src, dst) = (r * vd + g * hd, r * vd + tiled(g) * hd);
                    t[dst..dst + hd].copy_from_slice(&v[src..src + hd]);
                }
            }
            put_values(dw, &t, h, vd, &format!("l{l}.lin_out"), dt)?;
        } else {
            let a = format!("{p}.self_attn");
            for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                put_matrix(dw, ck, &format!("{a}.{n}.weight"), &format!("l{l}.{n}"), dt)?;
            }
            plus_one(dw, &format!("{a}.q_norm.weight"), &format!("l{l}.q_norm"))?;
            plus_one(dw, &format!("{a}.k_norm.weight"), &format!("l{l}.k_norm"))?;
        }
        if cfg.shared_inter > 0 {
            let m = format!("{p}.mlp.shared_expert");
            for (src, dst) in [
                ("gate_proj", "sh_gate"),
                ("up_proj", "sh_up"),
                ("down_proj", "sh_down"),
            ] {
                put_matrix(
                    dw,
                    ck,
                    &format!("{m}.{src}.weight"),
                    &format!("l{l}.{dst}"),
                    dt,
                )?;
            }
            put_matrix(
                dw,
                ck,
                &format!("{p}.mlp.shared_expert_gate.weight"),
                &format!("l{l}.sh_weight"),
                DType::F32,
            )?;
        }
    }
    plus_one(dw, &format!("{pf}norm.weight"), "norm")?;
    if !cfg.tie_embeddings && ck.has("lm_head.weight") {
        put_matrix(dw, ck, "lm_head.weight", "lm_head", dt.edge())?;
    }
    Ok(())
}

/// Pack the Hugging Face checkpoint in `src` into `out` with default options (RTN experts).
pub fn pack(src: &Path, out: &Path, dense_dtype: DType) -> Result<()> {
    pack_with(
        src,
        out,
        &PackOpts {
            dense: dense_dtype,
            quant: quant::QuantMethod::Rtn,
            alpha: 0.5,
            bundles: 0,
            channel_order: None,
        },
    )
}

/// Pack the Hugging Face checkpoint in `src` into `out`.
pub fn pack_with(src: &Path, out: &Path, opts: &PackOpts) -> Result<()> {
    let dense_dtype = opts.dense;
    let cfg_path = src.join("config.json");
    let cfg_json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("read {}", cfg_path.display()))?,
    )
    .with_context(|| format!("parse {}", cfg_path.display()))?;
    let cfg = ModelConfig::from_hf(&cfg_json)?;
    if cfg.hidden % quant::G != 0 || cfg.inter % quant::G != 0 {
        bail!(
            "hidden ({}) and expert intermediate size ({}) must be multiples of {}",
            cfg.hidden,
            cfg.inter,
            quant::G
        );
    }
    std::fs::create_dir_all(out)?;
    // made from an earlier pack's base.bin (see `store::BASE_PANELS`)
    match std::fs::remove_file(out.join(crate::store::BASE_PANELS)) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            return Err(e).context("remove the old base.panels.bin")
        }
        _ => {}
    }
    let ck = Checkpoint::open(src)?;
    let t0 = std::time::Instant::now();

    // ---- dense
    let mut dw = DenseWriter {
        w: BufWriter::with_capacity(1 << 22, File::create(out.join("dense.bin"))?),
        pos: 0,
        recs: BTreeMap::new(),
    };
    if cfg.family == "qwen3_5_moe" {
        pack_dense_qwen3_5(&mut dw, &ck, &cfg, dense_dtype)?;
    } else {
        put_matrix(
            &mut dw,
            &ck,
            "model.embed_tokens.weight",
            "embed",
            dense_dtype.edge(),
        )?;
        for l in 0..cfg.layers {
            let p = format!("model.layers.{l}.self_attn");
            for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                put_matrix(
                    &mut dw,
                    &ck,
                    &format!("{p}.{n}.weight"),
                    &format!("l{l}.{n}"),
                    dense_dtype,
                )?;
            }
            if cfg.qk_norm != crate::config::QkNorm::None {
                put_matrix(
                    &mut dw,
                    &ck,
                    &format!("{p}.q_norm.weight"),
                    &format!("l{l}.q_norm"),
                    DType::F32,
                )?;
                put_matrix(
                    &mut dw,
                    &ck,
                    &format!("{p}.k_norm.weight"),
                    &format!("l{l}.k_norm"),
                    DType::F32,
                )?;
            }
            put_matrix(
                &mut dw,
                &ck,
                &format!("model.layers.{l}.input_layernorm.weight"),
                &format!("l{l}.attn_norm"),
                DType::F32,
            )?;
            put_matrix(
                &mut dw,
                &ck,
                &format!("model.layers.{l}.post_attention_layernorm.weight"),
                &format!("l{l}.ffn_norm"),
                DType::F32,
            )?;
            put_matrix(
                &mut dw,
                &ck,
                &cfg.router_name(l),
                &format!("l{l}.router"),
                DType::F32,
            )?;
        }
        put_matrix(&mut dw, &ck, "model.norm.weight", "norm", DType::F32)?;
        if !cfg.tie_embeddings && ck.has("lm_head.weight") {
            put_matrix(
                &mut dw,
                &ck,
                "lm_head.weight",
                "lm_head",
                dense_dtype.edge(),
            )?;
        }
    }
    dw.w.flush()?;
    let dense_bytes = dw.pos;
    let recs = std::mem::take(&mut dw.recs);
    drop(dw);
    eprintln!(
        "dense: {:.1} MB in {:.0}s",
        dense_bytes as f64 / 1e6,
        t0.elapsed().as_secs_f64()
    );

    // ---- experts
    let (h, i) = (cfg.hidden, cfg.inter);
    let [.., down] = expert_mats(h, i);
    let (base_rec, low_payload) = (down.base.end, down.low.end);
    let lay = match opts.bundles {
        0 => None,
        n => Some(crate::bundles::Layout::new(&cfg, n)?),
    };
    if let Some(o) = &opts.channel_order {
        if o.len() != cfg.layers * cfg.experts || o.iter().any(|v| v.len() != i) {
            bail!(
                "channel order does not match {} experts of {i} channels",
                cfg.layers * cfg.experts
            );
        }
    }
    let low_rec = lay.map_or(align_up(low_payload), |l| l.record());
    let mut bw = BufWriter::with_capacity(1 << 22, File::create(out.join("base.bin"))?);
    let mut lw = BufWriter::with_capacity(1 << 22, File::create(out.join("low.bin"))?);
    for l in 0..cfg.layers {
        let recs: Vec<Result<(Vec<u8>, Vec<u8>)>> = (0..cfg.experts)
            .into_par_iter()
            .map(|e| {
                let names = cfg.expert_names(l, e);
                let mut base = Vec::with_capacity(base_rec);
                let mut low = Vec::with_capacity(low_rec);
                let mut ws = Vec::with_capacity(3);
                let fused = format!("{}layers.{l}.mlp.experts.", cfg.prefix());
                if ck.has(&format!("{fused}gate_up_proj")) {
                    // all experts in two tensors: [experts, 2 inter, hidden] and [experts, hidden, inter]
                    let n = format!("{fused}gate_up_proj");
                    let (mut gu, shape) = ck.f32_slice(&n, e)?;
                    ensure!(
                        shape == [2 * i, h],
                        "{n}: expert shape {shape:?}, expected {:?}",
                        [2 * i, h]
                    );
                    let up = gu.split_off(i * h);
                    ws.push((gu, i, h));
                    ws.push((up, i, h));
                    let n = format!("{fused}down_proj");
                    let (down, shape) = ck.f32_slice(&n, e)?;
                    ensure!(
                        shape == [h, i],
                        "{n}: expert shape {shape:?}, expected {:?}",
                        [h, i]
                    );
                    ws.push((down, h, i));
                }
                let stacked = !ws.is_empty();
                for (k, n) in names.iter().enumerate().filter(|_| !stacked) {
                    let (w, shape) = ck.f32(n)?;
                    let (rows, cols) = dims2(n, &shape)?;
                    let want = if k < 2 { (i, h) } else { (h, i) };
                    if (rows, cols) != want {
                        bail!("{n}: shape {:?}, expected {:?}", shape, want);
                    }
                    ws.push((w, rows, cols));
                }
                if let Some(o) = &opts.channel_order {
                    // most important channels first: a prefix of bundles is the best partial
                    // refinement. The float expert is unchanged; down's 64-column groups change.
                    let (g, rest) = ws.split_at_mut(1);
                    let (u, d) = rest.split_at_mut(1);
                    crate::bundles::permute_expert(
                        &o[l * cfg.experts + e],
                        &mut g[0].0,
                        &mut u[0].0,
                        &mut d[0].0,
                        h,
                    );
                }
                for (w, rows, cols) in &ws {
                    let (b, lo) = quant::quantize_matrix_nested_with(
                        w, *rows, *cols, opts.quant, None, opts.alpha,
                    );
                    base.extend_from_slice(&b);
                    low.extend_from_slice(&lo);
                }
                let low = match &lay {
                    Some(lay) => lay.bundle(&low),
                    None => {
                        low.resize(low_rec, 0);
                        low
                    }
                };
                Ok((base, low))
            })
            .collect();
        for r in recs {
            let (b, lo) = r?;
            bw.write_all(&b)?;
            lw.write_all(&lo)?;
        }
        eprintln!(
            "experts: layer {}/{} done ({:.0}s)",
            l + 1,
            cfg.layers,
            t0.elapsed().as_secs_f64()
        );
    }
    bw.flush()?;
    lw.flush()?;

    // the tokenizer, and the chat template `tidal serve` renders chat requests with
    for f in [
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    ] {
        if src.join(f).exists() {
            std::fs::copy(src.join(f), out.join(f))?;
        }
    }
    let meta = PackMeta {
        format: FORMAT.into(),
        config: cfg.clone(),
        dense_dtype,
        dense: recs,
        dense_bytes,
        base_rec,
        low_payload,
        low_rec,
        source: src.display().to_string(),
        quant: opts.quant,
        bundles: opts.bundles,
    };
    std::fs::write(out.join("tidal.json"), serde_json::to_string_pretty(&meta)?)?;
    let nexp = cfg.layers * cfg.experts;
    eprintln!(
        "packed {} experts: base {:.2} GB (RAM), low {:.2} GB (SSD), dense {:.2} GB, {:.0}s",
        nexp,
        (nexp * base_rec) as f64 / 1e9,
        (nexp * low_rec) as f64 / 1e9,
        dense_bytes as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod fp8_tests {
    use super::{e4m3, Checkpoint};
    use safetensors::{tensor::TensorView, Dtype};
    use std::collections::HashMap;

    #[test]
    fn e4m3_codes_decode_as_the_format_defines_them() {
        assert_eq!(e4m3(0x00), 0.0);
        assert_eq!(e4m3(0x38), 1.0); // exponent 7 = bias
        assert_eq!(e4m3(0xb8), -1.0);
        assert_eq!(e4m3(0x7e), 448.0); // the largest finite value
        assert_eq!(e4m3(0x08), 2f32.powi(-6)); // the smallest normal
        assert_eq!(e4m3(0x01), 2f32.powi(-9)); // the smallest subnormal
        assert_eq!(e4m3(0x3c), 1.5);
        assert!(e4m3(0x7f).is_nan() && e4m3(0xff).is_nan());
        // positive codes increase with their bits
        assert!((1..0x7f).all(|b: u8| e4m3(b) > e4m3(b - 1)));
    }

    #[test]
    fn an_fp8_matrix_is_scaled_block_by_block() {
        // 200 x 300: blocks of 128 x 128, 2 x 3 of them, the last ones partial
        let (rows, cols) = (200usize, 300usize);
        let codes: Vec<u8> = (0..rows * cols).map(|i| (i % 0x7e) as u8).collect();
        let scale: Vec<f32> = (0..6).map(|b| 0.5 + b as f32).collect();
        let sb: Vec<u8> = scale.iter().flat_map(|x| x.to_le_bytes()).collect();
        let dir = std::env::temp_dir().join(format!("tidal-fp8-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let views: HashMap<String, TensorView> = [
            (
                "w.weight".to_string(),
                TensorView::new(Dtype::F8_E4M3, vec![rows, cols], &codes).unwrap(),
            ),
            (
                "w.weight_scale_inv".to_string(),
                TensorView::new(Dtype::F32, vec![2, 3], &sb).unwrap(),
            ),
        ]
        .into_iter()
        .collect();
        safetensors::serialize_to_file(&views, &None, &dir.join("m.safetensors")).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        let (v, shape) = ck.f32("w.weight").unwrap();
        assert_eq!(shape, [rows, cols]);
        for (r, c) in [
            (0, 0),
            (127, 127),
            (128, 0),
            (0, 128),
            (199, 299),
            (150, 260),
        ] {
            let want = e4m3(codes[r * cols + c]) * scale[(r / 128) * 3 + c / 128];
            assert_eq!(v[r * cols + c], want, "row {r}, column {c}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}
