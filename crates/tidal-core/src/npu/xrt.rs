// SPDX-License-Identifier: AGPL-3.0-only
//! The NPU through AMD's runtime (XRT), by way of csrc/npu_xrt.cpp.

use super::{txn, Buf, Call, Device};
use anyhow::{bail, ensure, Result};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr};

/// FastFlowLM's matrix program for XDNA 2 (MIT, see vendor/fastflowlm/README.md).
static PROGRAM: &[u8] = include_bytes!("../../../../vendor/fastflowlm/dequant_mm_bfp.xclbin");

extern "C" {
    fn tn_open(xclbin: *const u8, bytes: usize, err: *mut c_char, n: usize) -> *mut c_void;
    fn tn_buf(
        npu: *mut c_void,
        bytes: usize,
        map: *mut *mut c_void,
        err: *mut c_char,
        n: usize,
    ) -> *mut c_void;
    fn tn_free(buf: *mut c_void);
    fn tn_flush(buf: *mut c_void, err: *mut c_char, n: usize) -> i32;
    fn tn_program(
        npu: *mut c_void,
        words: *const u32,
        count: u32,
        err: *mut c_char,
        n: usize,
    ) -> *mut c_void;
    fn tn_run(
        npu: *mut c_void,
        program: *mut c_void,
        y: *mut c_void,
        x: *mut c_void,
        w: *mut c_void,
        err: *mut c_char,
        n: usize,
    ) -> i32;
}

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryExA(name: *const c_char, file: *mut c_void, flags: u32) -> *mut c_void;
}

/// Load AMD's runtime from the Windows system folder. tidal.exe links it for loading on first
/// use (tidal-cli/build.rs), so without this check a PC without the driver would crash.
fn load_runtime() -> Result<()> {
    const SYSTEM32: u32 = 0x800;
    const WITH_ITS_FOLDER: u32 = 0x8;
    let dir = std::env::var("SystemRoot").unwrap_or_else(|_| r"C:\Windows".into());
    let amd = std::ffi::CString::new(format!(r"{dir}\System32\AMD\xrt_coreutil.dll"))?;
    // SAFETY: the names are NUL-terminated; the library stays loaded for the shim
    let found = unsafe {
        !LoadLibraryExA(c"xrt_coreutil.dll".as_ptr(), std::ptr::null_mut(), SYSTEM32).is_null()
            || !LoadLibraryExA(amd.as_ptr(), std::ptr::null_mut(), WITH_ITS_FOLDER).is_null()
    };
    ensure!(
        found,
        "no AMD NPU driver on this PC (xrt_coreutil.dll not found)"
    );
    Ok(())
}

/// An XRT object. XRT allows calls from several threads.
struct Handle(*mut c_void);
// SAFETY: the objects are reference-counted C++ handles with internal locking.
unsafe impl Send for Handle {}
// SAFETY: as above.
unsafe impl Sync for Handle {}

struct BufHandle(Handle);
impl Drop for BufHandle {
    fn drop(&mut self) {
        // SAFETY: made by tn_buf, freed once
        unsafe { tn_free(self.0 .0) }
    }
}

/// The NPU with the matrix program loaded. Lives as long as the process.
pub struct Npu {
    npu: Handle,
    programs: Mutex<HashMap<Call, Handle>>,
}

fn message(err: &[u8]) -> String {
    CStr::from_bytes_until_nul(err).map_or_else(
        |_| "unknown error".into(),
        |c| c.to_string_lossy().into_owned(),
    )
}

/// Call the shim with an error buffer; null or 0 means failure.
fn check<T: PartialEq>(none: T, f: impl FnOnce(*mut c_char, usize) -> T) -> Result<T> {
    let mut err = [0u8; 512];
    let v = f(err.as_mut_ptr() as *mut c_char, err.len());
    if v == none {
        bail!("NPU: {}", message(&err));
    }
    Ok(v)
}

impl Npu {
    pub fn open() -> Result<Self> {
        load_runtime()?;
        // SAFETY: the program outlives the call, which copies it
        let npu = check(std::ptr::null_mut(), |e, n| unsafe {
            tn_open(PROGRAM.as_ptr(), PROGRAM.len(), e, n)
        })?;
        Ok(Self {
            npu: Handle(npu),
            programs: Mutex::default(),
        })
    }
}

fn handle(b: &Buf) -> Result<*mut c_void> {
    match b.owner.downcast_ref::<BufHandle>() {
        Some(h) => Ok(h.0 .0),
        None => bail!("this buffer is not the NPU's"),
    }
}

impl Device for Npu {
    fn info(&self) -> &str {
        "AMD XDNA 2 NPU (FastFlowLM's matrix program)"
    }

    fn buf(&self, bytes: usize) -> Result<Buf> {
        let mut map = std::ptr::null_mut();
        // SAFETY: the device is open; `map` receives the CPU address
        let h = check(std::ptr::null_mut(), |e, n| unsafe {
            tn_buf(self.npu.0, bytes, &mut map, e, n)
        })?;
        // SAFETY: XRT maps `bytes` bytes at `map` until the handle is freed
        Ok(unsafe { Buf::new(map as *mut u8, bytes, Box::new(BufHandle(Handle(h)))) })
    }

    fn flush(&self, b: &Buf) -> Result<()> {
        let h = handle(b)?;
        // SAFETY: a live buffer handle
        check(0, |e, n| unsafe { tn_flush(h, e, n) }).map(|_| ())
    }

    fn run(&self, call: Call, y: &mut Buf, x: &Buf, w: &Buf) -> Result<()> {
        use super::layout::{w_bytes, x_bytes};
        let Call { rows, .. } = call;
        ensure!(
            y.bytes().len() >= 2 * rows * call.cols_out
                && x.bytes().len() >= x_bytes(rows, call.cols_in)
                && w.bytes().len() >= call.w_at + w_bytes(call.cols_out, call.cols_in),
            "NPU buffer too small for {call:?}"
        );
        let program = {
            let mut all = self.programs.lock();
            match all.get(&call) {
                Some(p) => p.0,
                None => {
                    let words = txn::program(call);
                    // SAFETY: the words outlive the call, which copies them
                    let p = check(std::ptr::null_mut(), |e, n| unsafe {
                        tn_program(self.npu.0, words.as_ptr(), words.len() as u32, e, n)
                    })?;
                    all.insert(call, Handle(p));
                    p
                }
            }
        };
        let (y, x, w) = (handle(y)?, handle(x)?, handle(w)?);
        // SAFETY: live handles; the program only touches the ranges checked above
        check(0, |e, n| unsafe {
            tn_run(self.npu.0, program, y, x, w, e, n)
        })
        .map(|_| ())
    }
}
