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

struct Ctx(*mut c_void);
unsafe impl Send for Ctx {}

pub struct Reader {
    ctx: parking_lot::Mutex<Ctx>,
}

fn msg(b: &[u8]) -> String {
    CStr::from_bytes_until_nul(b)
        .map(|c| c.to_string_lossy().into_owned())
        .unwrap_or_default()
}

impl Reader {
    pub fn open(path: &Path) -> Result<Self> {
        let lib =
            std::env::var("TIDAL_3FS_LIB").unwrap_or_else(|_| "libhf3fs_api_shared.so".into());
        let l = CString::new(lib)?;
        let p = CString::new(path.to_string_lossy().as_bytes())?;
        let mut c = std::ptr::null_mut();
        let mut err = [0u8; 512];
        let r = unsafe {
            tidal_hf3fs_open(
                l.as_ptr(),
                p.as_ptr(),
                64 << 20,
                &mut c,
                err.as_mut_ptr() as *mut c_char,
                err.len() as i32,
            )
        };
        if r != 0 {
            bail!("3FS reader: {}", msg(&err));
        }
        Ok(Self {
            ctx: parking_lot::Mutex::new(Ctx(c)),
        })
    }

    pub fn read_at(&self, buf: &mut [u8], off: u64) -> Result<()> {
        let c = self.ctx.lock();
        let mut err = [0u8; 512];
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
            bail!("{}", msg(&err));
        }
        Ok(())
    }
}
