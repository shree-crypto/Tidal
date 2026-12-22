// SPDX-License-Identifier: AGPL-3.0-only
//! Accelerators through PJRT plugins (OpenXLA's plugin C API): Google TPUs (`libtpu.so`),
//! AWS Trainium and Inferentia (the Neuron PJRT plugin), and any other device that ships a
//! PJRT plugin. Tidal's tiering stays on the host: the device runs dense matmuls on weights
//! uploaded once. Untested on real devices; see docs/HARDWARE.md.

use anyhow::{bail, Result};
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};

extern "C" {
    fn tidal_pjrt_open(
        path: *const c_char,
        info: *mut c_char,
        il: i32,
        err: *mut c_char,
        el: i32,
    ) -> i32;
    fn tidal_pjrt_compile_matmul(
        rows: i64,
        cols: i64,
        n: i64,
        exe: *mut *mut c_void,
        err: *mut c_char,
        el: i32,
    ) -> i32;
    fn tidal_pjrt_upload(
        data: *const f32,
        d0: i64,
        d1: i64,
        buf: *mut *mut c_void,
        err: *mut c_char,
        el: i32,
    ) -> i32;
    fn tidal_pjrt_matmul(
        exe: *mut c_void,
        w: *mut c_void,
        x: *const f32,
        n: i64,
        cols: i64,
        out: *mut f32,
        out_bytes: usize,
        err: *mut c_char,
        el: i32,
    ) -> i32;
}

fn errstr(b: &[u8]) -> String {
    CStr::from_bytes_until_nul(b)
        .map(|c| c.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// An opaque PJRT handle (device buffer or loaded executable) owned by the shim.
struct Ptr(*mut c_void);
// SAFETY: PJRT buffers and executables may be used from any thread; `Device` serialises the
// calls that run them with its `lock`.
unsafe impl Send for Ptr {}
// SAFETY: as above; the handle itself is never mutated after creation.
unsafe impl Sync for Ptr {}

/// One PJRT device with uploaded weights and compiled matmuls.
///
/// The shim keeps the plugin, client and device in process-wide statics, so only one `Device`
/// should exist per process. Handles are never freed: they live as long as the process.
pub struct Device {
    /// Description of the device as reported by the plugin.
    pub info: String,
    weights: HashMap<String, (Ptr, usize, usize)>,
    exes: parking_lot::Mutex<HashMap<(usize, usize, usize), Ptr>>,
    lock: parking_lot::Mutex<()>,
}

impl Device {
    /// Load a PJRT plugin, for example `/usr/lib/libtpu.so` or the Neuron PJRT plugin.
    pub fn open(plugin: &str) -> Result<Self> {
        let p = CString::new(plugin)?;
        let mut info = [0u8; 512];
        let mut err = [0u8; 1024];
        // SAFETY: `p` is NUL-terminated; the shim writes at most `info.len()` / `err.len()`
        // bytes into the two buffers.
        let r = unsafe {
            tidal_pjrt_open(
                p.as_ptr(),
                info.as_mut_ptr() as *mut c_char,
                info.len() as i32,
                err.as_mut_ptr() as *mut c_char,
                err.len() as i32,
            )
        };
        if r != 0 {
            bail!("PJRT plugin {plugin}: {}", errstr(&err));
        }
        Ok(Self {
            info: errstr(&info),
            weights: HashMap::new(),
            exes: parking_lot::Mutex::new(HashMap::new()),
            lock: parking_lot::Mutex::new(()),
        })
    }

    /// Upload a row-major f32 weight matrix [rows, cols] under `name`.
    pub fn upload(&mut self, name: &str, w: &[f32], rows: usize, cols: usize) -> Result<()> {
        anyhow::ensure!(
            w.len() == rows * cols,
            "PJRT upload {name}: {} floats for {rows}x{cols}",
            w.len()
        );
        let mut buf = std::ptr::null_mut();
        let mut err = [0u8; 1024];
        // SAFETY: `w` holds rows * cols floats (checked above), which the shim copies to the
        // device before returning; `buf` and `err` are valid out-parameters.
        let r = unsafe {
            tidal_pjrt_upload(
                w.as_ptr(),
                rows as i64,
                cols as i64,
                &mut buf,
                err.as_mut_ptr() as *mut c_char,
                err.len() as i32,
            )
        };
        if r != 0 {
            bail!("PJRT upload {name}: {}", errstr(&err));
        }
        self.weights
            .insert(name.to_string(), (Ptr(buf), rows, cols));
        Ok(())
    }

    /// True if a weight called `name` was uploaded.
    pub fn has(&self, name: &str) -> bool {
        self.weights.contains_key(name)
    }

    /// out[n, rows] = x[n, cols] . W[rows, cols]^T for an uploaded weight.
    pub fn matmul(&self, name: &str, x: &[f32], n: usize, out: &mut [f32]) -> Result<()> {
        let (w, rows, cols) = self
            .weights
            .get(name)
            .map(|(p, r, c)| (p.0, *r, *c))
            .ok_or_else(|| anyhow::anyhow!("{name} not on device"))?;
        anyhow::ensure!(
            x.len() >= n * cols && out.len() >= n * rows,
            "PJRT matmul {name}: buffers too small for {n} x {rows}x{cols}"
        );
        let mut err = [0u8; 1024];
        let exe = {
            let mut m = self.exes.lock();
            match m.get(&(rows, cols, n)) {
                Some(e) => e.0,
                None => {
                    let mut e = std::ptr::null_mut();
                    // SAFETY: `e` and `err` are valid out-parameters for the shim.
                    let r = unsafe {
                        tidal_pjrt_compile_matmul(
                            rows as i64,
                            cols as i64,
                            n as i64,
                            &mut e,
                            err.as_mut_ptr() as *mut c_char,
                            err.len() as i32,
                        )
                    };
                    if r != 0 {
                        bail!("PJRT compile {rows}x{cols}x{n}: {}", errstr(&err));
                    }
                    m.insert((rows, cols, n), Ptr(e));
                    e
                }
            }
        };
        let _g = self.lock.lock();
        // SAFETY: `exe` and `w` are live handles from this device; `x` has n * cols floats and
        // the shim writes at most `out.len() * 4` bytes into `out` (both checked above).
        let r = unsafe {
            tidal_pjrt_matmul(
                exe,
                w,
                x.as_ptr(),
                n as i64,
                cols as i64,
                out.as_mut_ptr(),
                out.len() * 4,
                err.as_mut_ptr() as *mut c_char,
                err.len() as i32,
            )
        };
        if r != 0 {
            bail!("PJRT matmul {name}: {}", errstr(&err));
        }
        Ok(())
    }
}

impl crate::model::DenseOffload for Device {
    fn matmul(&self, name: &str, x: &[f32], n: usize, out: &mut [f32]) -> bool {
        if !self.has(name) {
            return false;
        }
        match Device::matmul(self, name, x, n, out) {
            Ok(()) => true,
            Err(e) => {
                eprintln!("{e}; using the CPU");
                false
            }
        }
    }
}

/// Upload every dense matrix of `m` and route its dense matmuls to the device.
pub fn attach(m: &mut crate::model::Model, plugin: &str) -> Result<String> {
    let mut d = Device::open(plugin)?;
    for name in m.dense_matrices() {
        let (w, r, c) = m.dense_f32(&name);
        d.upload(&name, &w, r, c)?;
    }
    let info = d.info.clone();
    m.offload = Some(Box::new(d));
    Ok(info)
}
