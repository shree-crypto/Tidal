// SPDX-License-Identifier: AGPL-3.0-only
//! Direct (unbuffered) positioned reads, the same way on Linux and Windows.
//! Linux: O_DIRECT + pread. Windows: FILE_FLAG_NO_BUFFERING + ReadFile at an offset.
//! Offsets, lengths and buffers are 4096-byte aligned. If the file system refuses direct I/O
//! (tmpfs, some network mounts) the file is reopened buffered and `direct` reports false.

use anyhow::{Context, Result};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::fs::{File, OpenOptions};
use std::path::Path;

pub const ALIGN: usize = 4096;

pub fn align_up(n: usize) -> usize {
    n.div_ceil(ALIGN) * ALIGN
}

/// A heap buffer aligned to 4096 bytes.
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    pub fn new(len: usize) -> Self {
        let len = align_up(len.max(1));
        let layout = Layout::from_size_align(len, ALIGN).unwrap();
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "out of memory allocating {len} bytes");
        Self { ptr, len }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}
impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, Layout::from_size_align(self.len, ALIGN).unwrap()) }
    }
}

pub struct DirectFile {
    file: File,
    pub direct: bool,
}

impl DirectFile {
    pub fn open(path: &Path, try_direct: bool) -> Result<Self> {
        if try_direct {
            if let Ok(f) = open_direct(path) {
                // probe one aligned read; some file systems accept the flag but fail the read
                let mut probe = AlignedBuf::new(ALIGN);
                let len = f.metadata().map(|m| m.len()).unwrap_or(0);
                if len == 0 || read_at(&f, probe.as_mut_slice(), 0).is_ok() {
                    return Ok(Self {
                        file: f,
                        direct: true,
                    });
                }
            }
        }
        let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
        Ok(Self {
            file: f,
            direct: false,
        })
    }

    /// Read `buf.len()` bytes at `off`. With direct I/O both must be 4096-aligned.
    pub fn read_at(&self, buf: &mut [u8], off: u64) -> Result<()> {
        read_at(&self.file, buf, off)
    }
}

fn read_at(f: &File, buf: &mut [u8], mut off: u64) -> Result<()> {
    let mut done = 0usize;
    while done < buf.len() {
        let n = pread(f, &mut buf[done..], off)?;
        if n == 0 {
            // reading past EOF of a padded tail: the rest stays zero
            break;
        }
        done += n;
        off += n as u64;
    }
    Ok(())
}

#[cfg(unix)]
fn open_direct(path: &Path) -> std::io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    #[cfg(target_os = "linux")]
    let flags = libc::O_DIRECT;
    #[cfg(not(target_os = "linux"))]
    let flags = 0;
    OpenOptions::new().read(true).custom_flags(flags).open(path)
}
#[cfg(unix)]
fn pread(f: &File, buf: &mut [u8], off: u64) -> std::io::Result<usize> {
    use std::os::unix::fs::FileExt;
    f.read_at(buf, off)
}

#[cfg(windows)]
fn open_direct(path: &Path) -> std::io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
    OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS)
        .open(path)
}
#[cfg(windows)]
fn pread(f: &File, buf: &mut [u8], off: u64) -> std::io::Result<usize> {
    use std::os::windows::fs::FileExt;
    f.seek_read(buf, off)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    #[test]
    fn aligned_reads() {
        let dir = std::env::temp_dir().join(format!("tidal-dio-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("x.bin");
        let data: Vec<u8> = (0..3 * ALIGN).map(|i| (i % 251) as u8).collect();
        std::fs::File::create(&p).unwrap().write_all(&data).unwrap();
        let f = DirectFile::open(&p, true).unwrap();
        let mut b = AlignedBuf::new(ALIGN);
        f.read_at(b.as_mut_slice(), ALIGN as u64).unwrap();
        assert_eq!(b.as_slice(), &data[ALIGN..2 * ALIGN]);
        std::fs::remove_dir_all(&dir).ok();
    }
}
