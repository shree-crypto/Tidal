// SPDX-License-Identifier: AGPL-3.0-only
//! Optional reader for packs stored on DeepSeek 3FS (distributed NVMe file system), through its
//! user-space ring I/O. Select it with `TIDAL_IO=3fs`; `TIDAL_3FS_LIB` names the client library
//! (default `libhf3fs_api_shared.so`). Untested here: it needs a 3FS cluster. A 3FS FUSE mount
//! also works with the default readers, at FUSE speed.

use anyhow::{bail, Result};
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;

extern "C" {
    fn tidal_hf3fs_open(
        lib: *const c_char,
        path: *const c_char,
        cap: usize,
        out: *mut *mut c_void,
        err: *mut c_char,
        len: i32,
    ) -> i32;
    fn tidal_hf3fs_read(
        c: *mut c_void,
        dst: *mut c_void,
        off: usize,
        len: usize,
        err: *mut c_char,
        elen: i32,
    ) -> i32;
}

/// The shim's opaque context (ring, I/O buffer, file descriptor).
struct Ctx(*mut c_void);
// SAFETY: the context is not tied to a thread; every use goes through the Mutex in `Reader`,
// which the shim requires ("not thread safe: callers hold a lock").
unsafe impl Send for Ctx {}

/// Reads byte ranges of one file on a 3FS mount. Reads are serialised by a lock.
pub struct Reader {
    ctx: parking_lot::Mutex<Ctx>,
}

fn msg(b: &[u8]) -> String {
    CStr::from_bytes_until_nul(b)
        .map(|c| c.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Size of the shared-memory I/O buffer registered with 3FS; longer reads are split.
const IOV_BYTES: usize = 64 << 20;

impl Reader {
    /// Load the 3FS client library and register `path` for ring I/O.
    pub fn open(path: &Path) -> Result<Self> {
        let lib =
            std::env::var("TIDAL_3FS_LIB").unwrap_or_else(|_| "libhf3fs_api_shared.so".into());
        let l = CString::new(lib)?;
        let p = CString::new(path.to_string_lossy().as_bytes())?;
        let mut c = std::ptr::null_mut();
        let mut err = [0u8; 512];
        // SAFETY: both strings are NUL-terminated and outlive the call; `c` and `err` are valid
        // out-parameters and the shim writes at most `err.len()` bytes into `err`.
        let r = unsafe {
            tidal_hf3fs_open(
                l.as_ptr(),
                p.as_ptr(),
                IOV_BYTES,
                &mut c,
                err.as_mut_ptr() as *mut c_char,
                err.len() as i32,
            )
        };
        if r != 0 {
            bail!("3FS reader for {}: {}", path.display(), msg(&err));
        }
        Ok(Self {
            ctx: parking_lot::Mutex::new(Ctx(c)),
        })
    }

    /// Read `buf.len()` bytes at `off`. Past end of file the rest of `buf` is left unchanged.
    pub fn read_at(&self, buf: &mut [u8], off: u64) -> Result<()> {
        let c = self.ctx.lock();
        let mut err = [0u8; 512];
        // SAFETY: `c.0` is a live context from `tidal_hf3fs_open`, used under the lock; the shim
        // writes at most `buf.len()` bytes into `buf` and `err.len()` bytes into `err`.
        let r = unsafe {
            tidal_hf3fs_read(
                c.0,
                buf.as_mut_ptr() as *mut c_void,
                off as usize,
                buf.len(),
                err.as_mut_ptr() as *mut c_char,
                err.len() as i32,
            )
        };
        if r != 0 {
            bail!("3FS read of {} bytes at {off}: {}", buf.len(), msg(&err));
        }
        Ok(())
    }
}
