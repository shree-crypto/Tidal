// SPDX-License-Identifier: AGPL-3.0-only
//! Experts on the GPU through wgpu (Vulkan, DirectX 12 or Metal, whichever the system has).
//!
//! Every expert's base planes are uploaded once, one buffer per layer. Refinement planes stay
//! under Tidal's SSD cache and budget as before; when a refined expert runs, its low planes are
//! copied into a GPU-side slot pool (recency-evicted) unless already there. The kernels read the
//! nested format directly, dequantising on the fly, with f32 activations. Dense weights
//! (attention, router, embeddings) stay on the CPU for now.
//!
//! Tested here on Mesa's software Vulkan driver (lavapipe); real-GPU speed is unmeasured.

use anyhow::{bail, Context, Result};
use parking_lot::Mutex;
use std::collections::HashMap;
use wgpu::util::DeviceExt;

const SHADER: &str = include_str!("nested.wgsl");
/// Uniform slots are this far apart (WebGPU's minimum uniform offset alignment).
const PARAM_STRIDE: u64 = 256;

use crate::experts_gpu::ExpertGpu;
pub use crate::experts_gpu::{Job, Shape};

struct LowSlots {
    /// (layer * experts + expert) -> (slot, last use)
    map: HashMap<u32, (usize, u64)>,
    clock: u64,
    slots: usize,
}

/// Geometry of the expert matrices, in bytes unless noted.
pub struct GpuExperts {
    pub info: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    matmul: wgpu::ComputePipeline,
    silu: wgpu::ComputePipeline,
    base: Vec<wgpu::Buffer>,
    low_chunks: Vec<wgpu::Buffer>,
    slots_per_chunk: usize,
    /// low record stride on the GPU (payload rounded up to 256 bytes)
    low_stride: usize,
    low: Mutex<LowSlots>,
    dummy: wgpu::Buffer,
    shape: Shape,
    /// serialises submissions (one layer at a time)
    /// scratch buffers reused across calls (grown when a call needs more); also serializes calls
    run: Mutex<Option<Scratch>>,
    /// refined experts that ran on base planes because no GPU slot was free
    pub slot_misses: std::sync::atomic::AtomicU64,
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Names of the GPUs wgpu can see, with their backend.
pub fn adapters() -> Vec<String> {
    let inst = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    pollster::block_on(inst.enumerate_adapters(wgpu::Backends::all()))
        .into_iter()
        .map(|a| {
            let i = a.get_info();
            format!("{} ({:?}, {:?})", i.name, i.backend, i.device_type)
        })
        .collect()
}

impl GpuExperts {
    /// Open the best GPU and upload every expert's base planes (`base` holds them in key order:
    /// layer-major, `base_rec` bytes each). `low_slots` refinement records are kept on the GPU.
    pub fn new(shape: Shape, base: &[u8], low_slots: usize) -> Result<Self> {
        let inst =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        }))
        .context("no GPU adapter found")?;
        let ai = adapter.get_info();
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("tidal"),
            required_limits: limits.clone(),
            ..Default::default()
        }))
        .context("could not open the GPU")?;
        let layer_bytes = shape.experts * shape.base_rec;
        let max_bind = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
        if layer_bytes as u64 > max_bind {
            bail!(
                "one layer's base planes ({} MB) exceed this GPU's buffer limit ({} MB)",
                layer_bytes >> 20,
                max_bind >> 20
            );
        }
        anyhow::ensure!(
            base.len() == shape.layers * layer_bytes,
            "base planes: {} bytes, expected {}",
            base.len(),
            shape.layers * layer_bytes
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tidal nested"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tidal"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(32),
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tidal"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipe = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let (matmul, silu) = (pipe("matmul"), pipe("silu_mul"));
        let base_bufs = base
            .chunks(layer_bytes)
            .enumerate()
            .map(|(l, c)| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("base l{l}")),
                    contents: c,
                    usage: wgpu::BufferUsages::STORAGE,
                })
            })
            .collect();
        let low_stride = shape.low_payload.div_ceil(256) * 256;
        let slots_per_chunk = ((max_bind / low_stride as u64) as usize).clamp(1, 64);
        let chunks = low_slots.div_ceil(slots_per_chunk);
        let low_chunks = (0..chunks)
            .map(|c| {
                let n = slots_per_chunk.min(low_slots - c * slots_per_chunk);
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("low chunk {c}")),
                    size: (n * low_stride) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();
        let dummy = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dummy"),
            size: 256,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        Ok(Self {
            info: format!(
                "{} ({:?}, {:?}), {} MB of base planes, {} refinement slots",
                ai.name,
                ai.backend,
                ai.device_type,
                base.len() >> 20,
                low_slots
            ),
            device,
            queue,
            layout,
            matmul,
            silu,
            base: base_bufs,
            low_chunks,
            slots_per_chunk,
            low_stride,
            low: Mutex::new(LowSlots {
                map: HashMap::new(),
                clock: 0,
                slots: low_slots,
            }),
            dummy,
            shape,
            run: Mutex::new(None),
            slot_misses: Default::default(),
        })
    }

    /// A GPU slot holding the low planes of (l, e), uploading them if needed. Slots listed in
    /// `busy` (used by this submission) are never evicted. None if no slot can be freed.
    fn slot(&self, l: usize, e: usize, data: &[u8], busy: &[usize]) -> Option<usize> {
        let key = (l * self.shape.experts + e) as u32;
        let mut s = self.low.lock();
        s.clock += 1;
        let now = s.clock;
        if let Some(v) = s.map.get_mut(&key) {
            v.1 = now;
            return Some(v.0);
        }
        let slot = if s.map.len() < s.slots {
            let used: std::collections::HashSet<usize> = s.map.values().map(|v| v.0).collect();
            (0..s.slots).find(|i| !used.contains(i))?
        } else {
            let (&k, &(slot, _)) = s
                .map
                .iter()
                .filter(|(_, v)| !busy.contains(&v.0))
                .min_by_key(|(_, v)| v.1)?;
            s.map.remove(&k);
            slot
        };
        s.map.insert(key, (slot, now));
        let (c, i) = (slot / self.slots_per_chunk, slot % self.slots_per_chunk);
        self.queue.write_buffer(
            &self.low_chunks[c],
            (i * self.low_stride) as u64,
            &data[..self.shape.low_payload],
        );
        Some(slot)
    }

    /// Run the experts of layer `l`. `x` holds, per job and in job order, that job's token rows
    /// ([tokens, hidden] each, concatenated). Returns each job's output rows the same way.
    fn run_layer_impl(&self, l: usize, jobs: &[Job], x: &[f32]) -> Result<Vec<f32>> {
        let sh = self.shape;
        let (h, inter) = (sh.hidden, sh.inter);
        let total: usize = jobs.iter().map(|j| j.tokens).sum();
        anyhow::ensure!(x.len() == total * h, "input rows do not match the jobs");
        if total == 0 {
            return Ok(Vec::new());
        }
        let mut scratch = self.run.lock();
        // refinement slots first (uploads are queued ahead of this submission)
        let mut busy = Vec::new();
        let slots: Vec<Option<usize>> = jobs
            .iter()
            .map(|j| {
                let s = j.low.and_then(|d| self.slot(l, j.expert, d, &busy));
                if j.low.is_some() && s.is_none() {
                    self.slot_misses
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                if let Some(v) = s {
                    busy.push(v);
                }
                s
            })
            .collect();
        let d = &self.device;
        let f = 4u64;
        let out_bytes = (total * h) as u64 * f;
        let need = [
            (total * h) as u64 * f,
            (2 * total * inter) as u64 * f,
            out_bytes,
            (jobs.len() * 4) as u64 * PARAM_STRIDE,
        ];
        if scratch
            .as_ref()
            .is_none_or(|s| s.cap.iter().zip(&need).any(|(c, n)| c < n))
        {
            // grow to 1.5x what this call needs, so slowly growing batches don't reallocate often
            let cap = need.map(|n| (n + n / 2).next_multiple_of(256));
            *scratch = Some(Scratch::new(d, cap));
        }
        let sc = scratch.as_ref().unwrap();
        let (xin, act, out, staging, pbuf) = (&sc.xin, &sc.act, &sc.out, &sc.staging, &sc.params);
        self.queue.write_buffer(xin, 0, as_bytes(x));
        // 4 dispatches per job: gate, up, silu*up, down
        let mut params: Vec<u8> = vec![0; jobs.len() * 4 * PARAM_STRIDE as usize];
        let mut put = |k: usize, v: [u32; 8]| {
            let o = k * PARAM_STRIDE as usize;
            params[o..o + 32].copy_from_slice(as_bytes_u32(&v));
        };
        let (mut xo, mut ao) = (0usize, 0usize);
        let mut plan = Vec::with_capacity(jobs.len());
        for (i, j) in jobs.iter().enumerate() {
            let m = j.tokens;
            let bo = j.expert * sh.base_rec;
            let (has, lo) = match slots[i] {
                Some(s) => (1u32, (s % self.slots_per_chunk) * self.low_stride),
                None => (0u32, 0),
            };
            let w = |b: usize| (b / 4) as u32;
            put(
                4 * i,
                [
                    inter as u32,
                    h as u32,
                    m as u32,
                    w(bo + sh.eoff_base[0]),
                    w(lo + sh.eoff_low[0]),
                    has,
                    xo as u32,
                    ao as u32,
                ],
            );
            put(
                4 * i + 1,
                [
                    inter as u32,
                    h as u32,
                    m as u32,
                    w(bo + sh.eoff_base[1]),
                    w(lo + sh.eoff_low[1]),
                    has,
                    xo as u32,
                    (ao + m * inter) as u32,
                ],
            );
            put(4 * i + 2, [(m * inter) as u32, 0, 0, 0, 0, 0, ao as u32, 0]);
            put(
                4 * i + 3,
                [
                    h as u32,
                    inter as u32,
                    m as u32,
                    w(bo + sh.eoff_base[2]),
                    w(lo + sh.eoff_low[2]),
                    has,
                    ao as u32,
                    xo as u32,
                ],
            );
            plan.push((m, slots[i].map(|s| s / self.slots_per_chunk)));
            xo += m * h;
            ao += 2 * m * inter;
        }
        self.queue.write_buffer(pbuf, 0, &params);
        let low_buf = |c: Option<usize>| match c {
            Some(c) => &self.low_chunks[c],
            None => self.low_chunks.first().unwrap_or(&self.dummy),
        };
        let bind = |c: Option<usize>, xb: &wgpu::Buffer, yb: &wgpu::Buffer| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.base[l].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: low_buf(c).as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: xb.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: yb.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: pbuf,
                            offset: 0,
                            size: wgpu::BufferSize::new(32),
                        }),
                    },
                ],
            })
        };
        let mut groups: HashMap<Option<usize>, (wgpu::BindGroup, wgpu::BindGroup)> = HashMap::new();
        for &(_, c) in &plan {
            groups
                .entry(c)
                .or_insert_with(|| (bind(c, xin, act), bind(c, act, out)));
        }
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for (i, &(m, c)) in plan.iter().enumerate() {
                let (bin, bdown) = &groups[&c];
                let off = |k: usize| ((4 * i + k) as u64 * PARAM_STRIDE) as u32;
                let wg = |rows: usize| rows.div_ceil(64) as u32;
                pass.set_pipeline(&self.matmul);
                pass.set_bind_group(0, bin, &[off(0)]);
                pass.dispatch_workgroups(wg(inter), m as u32, 1);
                pass.set_bind_group(0, bin, &[off(1)]);
                pass.dispatch_workgroups(wg(inter), m as u32, 1);
                pass.set_pipeline(&self.silu);
                pass.set_bind_group(0, bin, &[off(2)]);
                pass.dispatch_workgroups(wg(m * inter), 1, 1);
                pass.set_pipeline(&self.matmul);
                pass.set_bind_group(0, bdown, &[off(3)]);
                pass.dispatch_workgroups(wg(h), m as u32, 1);
            }
        }
        enc.copy_buffer_to_buffer(out, 0, staging, 0, out_bytes);
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..out_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        d.poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow::anyhow!("GPU wait: {e:?}"))?;
        rx.recv()
            .context("GPU readback")?
            .map_err(|e| anyhow::anyhow!("GPU readback: {e:?}"))?;
        let v = slice
            .get_mapped_range()
            .map_err(|e| anyhow::anyhow!("GPU readback: {e:?}"))?;
        let mut y = vec![0f32; total * h];
        as_bytes_mut(&mut y).copy_from_slice(&v);
        drop(v);
        staging.unmap();
        Ok(y)
    }
}

impl ExpertGpu for GpuExperts {
    fn info(&self) -> &str {
        &self.info
    }
    fn run_layer(&self, l: usize, jobs: &[Job], x: &[f32]) -> Result<Vec<f32>> {
        self.run_layer_impl(l, jobs, x)
    }
    fn uploads(&self) -> u64 {
        self.slot_misses.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// Per-call buffers kept between calls: input rows, activations, output, readback, parameters.
struct Scratch {
    cap: [u64; 4],
    xin: wgpu::Buffer,
    act: wgpu::Buffer,
    out: wgpu::Buffer,
    staging: wgpu::Buffer,
    params: wgpu::Buffer,
}

impl Scratch {
    fn new(d: &wgpu::Device, cap: [u64; 4]) -> Self {
        use wgpu::BufferUsages as U;
        let mk = |label, size, usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        Self {
            cap,
            xin: mk("x", cap[0], U::STORAGE | U::COPY_DST),
            act: mk("act", cap[1], U::STORAGE),
            out: mk("y", cap[2], U::STORAGE | U::COPY_SRC),
            staging: mk("readback", cap[2], U::MAP_READ | U::COPY_DST),
            params: mk("params", cap[3], U::UNIFORM | U::COPY_DST),
        }
    }
}

fn as_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding and any bit pattern is a valid u8
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}
fn as_bytes_u32(v: &[u32]) -> &[u8] {
    // SAFETY: as above
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}
fn as_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    // SAFETY: as above; every byte pattern is a valid f32
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{base_bytes, dequant_row_nested, low_bytes, quantize_matrix_nested};

    fn rng(s: &mut u64) -> f32 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        ((*s >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0
    }

    fn dequant(base: &[u8], low: Option<&[u8]>, rows: usize, cols: usize) -> Vec<f32> {
        let (bb, lb) = (base_bytes(1, cols), low_bytes(1, cols));
        let mut w = vec![0f32; rows * cols];
        for r in 0..rows {
            let l = low.map(|l| &l[r * lb..(r + 1) * lb]);
            dequant_row_nested(
                &base[r * bb..(r + 1) * bb],
                l,
                &mut w[r * cols..(r + 1) * cols],
            );
        }
        w
    }

    fn mv(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        (0..rows)
            .map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum())
            .collect()
    }

    /// GPU experts match an f32 reference built from the same nested planes, with and without
    /// refinement planes. Skips when no GPU (or software Vulkan driver) is present.
    #[test]
    fn gpu_experts_match_f32_reference() {
        if adapters().is_empty() {
            assert!(
                std::env::var_os("TIDAL_REQUIRE_GPU").is_none(),
                "TIDAL_REQUIRE_GPU is set but no GPU adapter was found"
            );
            eprintln!("skipped: no GPU adapter (install a Vulkan driver, e.g. Mesa lavapipe)");
            return;
        }
        let (layers, experts, hidden, inter) = (2, 3, 128, 192);
        let mut s = 7u64;
        let mut base = Vec::new();
        let mut lows = Vec::new(); // [layer][expert] -> low payload
        let mut ws = Vec::new(); // (base planes, low planes) per matrix
        let sizes = [(inter, hidden), (inter, hidden), (hidden, inter)];
        let mut eoff_base = [0; 3];
        let mut eoff_low = [0; 3];
        let (mut ob, mut ol) = (0, 0);
        for (k, &(r, c)) in sizes.iter().enumerate() {
            eoff_base[k] = ob;
            eoff_low[k] = ol;
            ob += base_bytes(r, c);
            ol += low_bytes(r, c);
        }
        let base_rec = ob.div_ceil(256) * 256;
        for _ in 0..layers {
            let mut lrow = Vec::new();
            for _ in 0..experts {
                let mut rec = vec![0u8; base_rec];
                let mut low = vec![0u8; ol];
                let mut mats = Vec::new();
                for (k, &(r, c)) in sizes.iter().enumerate() {
                    let w: Vec<f32> = (0..r * c).map(|_| rng(&mut s) * 0.1).collect();
                    let (b, lo) = quantize_matrix_nested(&w, r, c);
                    rec[eoff_base[k]..eoff_base[k] + b.len()].copy_from_slice(&b);
                    low[eoff_low[k]..eoff_low[k] + lo.len()].copy_from_slice(&lo);
                    mats.push((b, lo));
                }
                base.extend_from_slice(&rec);
                lrow.push(low);
                ws.push(mats);
            }
            lows.push(lrow);
        }
        let shape = Shape {
            layers,
            experts,
            hidden,
            inter,
            base_rec,
            low_payload: ol,
            eoff_base,
            eoff_low,
        };
        let g = GpuExperts::new(shape, &base, 2).expect("GPU init");
        for l in 0..layers {
            // expert 0: 2 tokens refined; expert 2: 1 token base-only; expert 1: refined
            let jobs = [
                Job {
                    expert: 0,
                    tokens: 2,
                    base: &base[(l * experts + 0) * base_rec..(l * experts + 0 + 1) * base_rec],
                    low: Some(&lows[l][0]),
                },
                Job {
                    expert: 2,
                    tokens: 1,
                    base: &base[(l * experts + 2) * base_rec..(l * experts + 2 + 1) * base_rec],
                    low: None,
                },
                Job {
                    expert: 1,
                    tokens: 1,
                    base: &base[(l * experts + 1) * base_rec..(l * experts + 1 + 1) * base_rec],
                    low: Some(&lows[l][1]),
                },
            ];
            let x: Vec<f32> = (0..4 * hidden).map(|_| rng(&mut s)).collect();
            let y = g.run_layer(l, &jobs, &x).unwrap();
            let mut row = 0;
            for j in &jobs {
                let m = &ws[l * experts + j.expert];
                let refined = j.low.is_some();
                let w: Vec<Vec<f32>> = sizes
                    .iter()
                    .zip(m)
                    .map(|(&(r, c), (b, lo))| dequant(b, refined.then_some(lo.as_slice()), r, c))
                    .collect();
                for _ in 0..j.tokens {
                    let xs = &x[row * hidden..(row + 1) * hidden];
                    let gt = mv(&w[0], xs, inter, hidden);
                    let up = mv(&w[1], xs, inter, hidden);
                    let a: Vec<f32> = gt
                        .iter()
                        .zip(&up)
                        .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                        .collect();
                    let want = mv(&w[2], &a, hidden, inter);
                    let got = &y[row * hidden..(row + 1) * hidden];
                    for (a, b) in want.iter().zip(got) {
                        assert!(
                            (a - b).abs() <= 1e-3 * (1.0 + a.abs()),
                            "layer {l} expert {}: {a} vs {b}",
                            j.expert
                        );
                    }
                    row += 1;
                }
            }
        }
    }
}
