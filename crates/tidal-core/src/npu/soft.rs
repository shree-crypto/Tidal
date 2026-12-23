// SPDX-License-Identifier: AGPL-3.0-only
//! The NPU program's arithmetic on the CPU, from the same buffers: weights and inputs with the
//! NPU's rounding, products summed in f32, output rounded to bf16. Slow; for tests and for
//! measuring quality without an NPU (`--npu emulate`).

use super::layout::{bf16_down, unpack_w_row, unpack_x_row};
use super::{Buf, Call, Device};
use anyhow::Result;
use rayon::prelude::*;

pub struct Soft;

impl Device for Soft {
    fn info(&self) -> &str {
        "emulated NPU (slow, for testing)"
    }

    fn buf(&self, bytes: usize) -> Result<Buf> {
        // u64s, so that the buffer is aligned like the NPU's
        let mut v = vec![0u64; bytes.div_ceil(8)];
        let p = v.as_mut_ptr() as *mut u8;
        // SAFETY: the vector's memory does not move when the vector does, and it covers `bytes`
        Ok(unsafe { Buf::new(p, bytes, Box::new(v)) })
    }

    fn flush(&self, _: &Buf) -> Result<()> {
        Ok(())
    }

    fn timed(&self) -> bool {
        false
    }

    fn run(&self, c: Call, y: &mut Buf, x: &Buf, w: &Buf) -> Result<()> {
        let (n, m) = (c.cols_in, c.cols_out);
        let mut wf = vec![0f32; n * m];
        wf.par_chunks_exact_mut(n)
            .enumerate()
            .for_each(|(r, o)| unpack_w_row(&w.bytes()[c.w_at..], r, o));
        y.bytes_mut()[..2 * c.rows * m]
            .par_chunks_exact_mut(2 * m)
            .enumerate()
            .for_each(|(r, y)| {
                let mut xr = vec![0f32; n];
                unpack_x_row(x.bytes(), r, &mut xr);
                for (o, w) in y.chunks_exact_mut(2).zip(wf.chunks_exact(n)) {
                    let mut acc = [0f32; 16];
                    for (a, b) in xr.chunks_exact(16).zip(w.chunks_exact(16)) {
                        for i in 0..16 {
                            acc[i] += a[i] * b[i];
                        }
                    }
                    let mut v: f32 = acc.iter().sum();
                    if c.silu {
                        v /= 1.0 + (-bf16_down(v)).exp();
                    }
                    o.copy_from_slice(&((bf16_down(v).to_bits() >> 16) as u16).to_le_bytes());
                }
            });
        Ok(())
    }
}
