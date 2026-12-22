// SPDX-License-Identifier: AGPL-3.0-only
//! Direct (unbuffered) positioned reads, the same way on Linux and Windows.
//! Linux: O_DIRECT + pread. Windows: FILE_FLAG_NO_BUFFERING + ReadFile at an offset.
//! Offsets, lengths and buffers are 4096-byte aligned. If the file system refuses direct I/O
//! (tmpfs, some network mounts) the file is reopened buffered and `direct` reports false.

use anyhow::{Context, Result};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::fs::File;
use std::path::Path;

/// Alignment required by unbuffered I/O on both platforms (one page / sector multiple).
pub const ALIGN: usize = 4096;

/// Round `n` up to a multiple of [`ALIGN`]. Panics if the result does not fit in `usize`.
///
/// ```
/// use tidal_core::dio::align_up;
/// assert_eq!(align_up(0), 0);
/// assert_eq!(align_up(1), 4096);
/// assert_eq!(align_up(4096), 4096);
/// assert_eq!(align_up(4097), 8192);
/// ```
pub fn align_up(n: usize) -> usize {
    // checked: a wrapped product would round a huge size (e.g. from a crafted pack) down to 0
    n.div_ceil(ALIGN)
        .checked_mul(ALIGN)
        .expect("size overflows when rounded up to 4096")
}

/// A zero-initialised heap buffer aligned to 4096 bytes, its length rounded up to 4096.
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}
// SAFETY: AlignedBuf uniquely owns its allocation, like a Box<[u8]>; shared access only reads.
unsafe impl Send for AlignedBuf {}
// SAFETY: as above; `&AlignedBuf` gives out only `&[u8]`.
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    /// Allocate a zeroed buffer of `len` bytes rounded up to a multiple of 4096 (at least 4096).
    /// Panics if the size overflows or the allocation fails.
    pub fn new(len: usize) -> Self {
        let len = align_up(len.max(1));
        let layout = Layout::from_size_align(len, ALIGN).expect("buffer size overflows");
        // SAFETY: `layout` has a non-zero size (len >= ALIGN).
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "out of memory allocating {len} bytes");
        Self { ptr, len }
    }
    /// Length in bytes: a multiple of 4096, never 0.
    pub fn len(&self) -> usize {
        self.len
    }
    /// Always false: [`AlignedBuf::new`] allocates at least 4096 bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// The whole buffer as a byte slice.
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` points to `len` initialised (zeroed) bytes owned by self.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    /// The whole buffer as a mutable byte slice.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as in `as_slice`, and `&mut self` guarantees exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}
impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from `alloc_zeroed` with this same size and alignment.
        unsafe { dealloc(self.ptr, Layout::from_size_align(self.len, ALIGN).unwrap()) }
    }
}

/// A read-only file opened for unbuffered I/O when the file system allows it.
pub struct DirectFile {
    file: File,
    /// true if reads bypass the OS page cache
    pub direct: bool,
}

impl DirectFile {
    /// Open `path`, unbuffered if `try_direct` and the file system supports it, else buffered.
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
            // end of file: the rest of `buf` is left as it was (packs pad every record to
            // ALIGN, so this only happens with a truncated file)
            break;
        }
        done += n;
        off += n as u64;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn open_direct(path: &Path) -> std::io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
}
/// Other Unix systems have no O_DIRECT; refusing here makes `open` fall back to buffered reads
/// and report `direct: false` instead of claiming unbuffered I/O it does not do.
#[cfg(all(unix, not(target_os = "linux")))]
fn open_direct(_path: &Path) -> std::io::Result<File> {
    Err(std::io::ErrorKind::Unsupported.into())
}
#[cfg(unix)]
fn pread(f: &File, buf: &mut [u8], off: u64) -> std::io::Result<usize> {
    use std::os::unix::fs::FileExt;
    f.read_at(buf, off)
}

#[cfg(windows)]
fn open_direct(path: &Path) -> std::io::Result<File> {
    use std::{fs::OpenOptions, os::windows::fs::OpenOptionsExt};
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
        // `direct` only claims unbuffered I/O the platform really does
        #[cfg(all(unix, not(target_os = "linux")))]
        assert!(!f.direct, "no O_DIRECT on this platform");
        let buffered = DirectFile::open(&p, false).unwrap();
        assert!(!buffered.direct);
        buffered
            .read_at(b.as_mut_slice(), 2 * ALIGN as u64)
            .unwrap();
        assert_eq!(b.as_slice(), &data[2 * ALIGN..]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn align_up_rounds_to_pages() {
        assert_eq!(align_up(0), 0);
        assert_eq!(align_up(1), ALIGN);
        assert_eq!(align_up(ALIGN), ALIGN);
        assert_eq!(align_up(ALIGN + 1), 2 * ALIGN);
        let b = AlignedBuf::new(10);
        assert_eq!(b.len(), ALIGN);
        assert_eq!(b.as_slice().as_ptr() as usize % ALIGN, 0);
        assert!(b.as_slice().iter().all(|&x| x == 0));
    }

    #[test]
    #[should_panic(expected = "overflows")]
    fn align_up_refuses_to_wrap() {
        align_up(usize::MAX);
    }

    #[test]
    fn short_tail_reads_leave_the_rest_untouched() {
        let dir = std::env::temp_dir().join(format!("tidal-dio-tail-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("x.bin");
        std::fs::write(&p, vec![7u8; 100]).unwrap();
        let f = DirectFile::open(&p, false).unwrap();
        assert!(!f.direct);
        let mut b = AlignedBuf::new(ALIGN);
        f.read_at(b.as_mut_slice(), 0).unwrap();
        assert!(b.as_slice()[..100].iter().all(|&x| x == 7));
        assert!(b.as_slice()[100..].iter().all(|&x| x == 0));
        assert!(DirectFile::open(&dir.join("missing"), false).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
