// SPDX-License-Identifier: AGPL-3.0-only
//! Data layouts of FastFlowLM's `dequant_mm_Q4_1_bfp16` NPU program (MIT, see
//! vendor/fastflowlm), written from its README and host code.
//!
//! The program computes `Y[L, out] = act(X[L, in] W[out, in]^T)` for `L`, `in` and `out`
//! multiples of 512:
//! - `W`: blocks of 32 rows x 256 columns of 4-bit codes with a bf16 scale and minimum per 32
//!   columns ("q4nx" Q4_1). Tidal's nested planes convert to it with only the scale and minimum
//!   rounded from f16 to bf16.
//! - `X`: 8 values share one exponent byte, then 8 signed bytes (bfp16ebs8), in the order the
//!   NPU's cores read them.
//! - `Y`: bf16, row by row.

use crate::quant::{BASE_GROUP, G, LOW_GROUP};
use half::{bf16, f16};

/// Rows, inputs and outputs of a call are multiples of this.
pub const STEP: usize = 512;
/// Rows of X one core row works on.
const CORE_ROWS: usize = 128;
const W_ROWS: usize = 32;
const W_COLS: usize = 256;
/// Bytes of one 32 x 256 weight block: 256 scales, 256 minimums (bf16), 8192 4-bit codes.
const W_BLOCK: usize = 5120;

/// Bytes of a `[rows, cols]` weight matrix on the NPU.
pub const fn w_bytes(rows: usize, cols: usize) -> usize {
    rows * cols / 8 * 5
}

/// Bytes of an `[rows, cols]` input on the NPU.
pub const fn x_bytes(rows: usize, cols: usize) -> usize {
    rows * cols / 8 * 9
}

/// Offset of the weight block that holds row block `r` (of 32 rows) and column block `c`: two
/// row blocks are interleaved, because a pair of cores reads both.
fn w_block_at(r: usize, c: usize, col_blocks: usize) -> usize {
    ((r / 2 * col_blocks + c) * 2 + r % 2) * W_BLOCK
}

/// Convert nested rows (`rows` x `cols`, row by row) to the NPU's weight layout.
/// Refined: `w = m + (4 hi + lo) s`. Base only: `w = m + (4 hi + 1.5) s`.
pub fn pack_w(base: &[u8], low: Option<&[u8]>, rows: usize, cols: usize, out: &mut [u8]) {
    assert!(rows.is_multiple_of(2 * W_ROWS) && cols.is_multiple_of(W_COLS));
    assert_eq!(out.len(), w_bytes(rows, cols));
    let (gpr, blocks) = (cols / G, cols / W_COLS);
    let code = |b: &[u8], i: usize| (b[i % 16] >> (2 * (i / 16))) & 3;
    out.fill(0);
    for r in 0..rows {
        // the 32 rows of a block are two planes of 16; a byte holds rows 2k (low) and 2k + 1
        let (rb, ri) = (r / W_ROWS, r % W_ROWS);
        let (plane, byte, shift) = (1024 + ri / 16 * 2048, ri % 16 / 2, ri % 2 * 4);
        for g in 0..gpr {
            let b = &base[(r * gpr + g) * BASE_GROUP..][..BASE_GROUP];
            let s = f16::from_le_bytes([b[0], b[1]]).to_f32();
            let m = f16::from_le_bytes([b[2], b[3]]).to_f32();
            let lo = low.map(|l| &l[(r * gpr + g) * LOW_GROUP..][..LOW_GROUP]);
            let (d, m) = match lo {
                Some(_) => (s, m),
                None => (4.0 * s, m + 1.5 * s),
            };
            let (d, m) = (
                bf16::from_f32(d).to_le_bytes(),
                bf16::from_f32(m).to_le_bytes(),
            );
            let o = &mut out[w_block_at(rb, g * G / W_COLS, blocks)..][..W_BLOCK];
            let c0 = g * G % W_COLS;
            for half in 0..2 {
                let at = ((c0 / 32 + half) * W_ROWS + ri) * 2;
                o[at..at + 2].copy_from_slice(&d);
                o[512 + at..514 + at].copy_from_slice(&m);
            }
            for i in 0..G {
                let q = match lo {
                    Some(lo) => 4 * code(&b[4..], i) + code(lo, i),
                    None => code(&b[4..], i),
                };
                o[plane + (c0 + i) * 8 + byte] |= q << shift;
            }
        }
    }
}

/// 8 values as one shared exponent byte and 8 signed bytes `q`: `v = q * 2^(exp - 133)`.
/// Rounds to nearest (FastFlowLM's packer rounds down, which adds a bias).
#[inline]
fn block8(v: &[f32], out: &mut [u8]) {
    let mut top = 0u32;
    for x in v {
        top = top.max(x.to_bits() >> 23 & 0xff);
    }
    // f32 and bfp16 share the exponent range; infinities and NaN become the largest finite value
    let top = top.min(254);
    out[0] = top as u8;
    // 2^(133 - top), in two steps because it can exceed f32's range
    let up = f32::from_bits((260 - top.max(7)).min(254) << 23);
    for (o, x) in out[1..9].iter_mut().zip(v) {
        *o = (x * up).round_ties_even().clamp(-128.0, 127.0) as i8 as u8;
    }
}

/// Offset of the 8-value block for row `r`, columns `c..c + 8`.
#[inline]
fn x_block_at(r: usize, c: usize, cols: usize) -> usize {
    let slab = (r / CORE_ROWS * (cols / STEP) + c / STEP) * x_bytes(CORE_ROWS, STEP);
    // inside a slab: k slice of 256, 16-row group, k tile of 8 columns, 8-row tile, row
    let tile = ((c % STEP / 256 * 8 + r % CORE_ROWS / 16) * 32 + c % 256 / 8) * 2 + r % 16 / 8;
    slab + tile * 72 + r % 8 * 9
}

/// Put row `r` of an input with `cols` columns into the NPU's layout.
pub fn pack_x_row(row: &[f32], r: usize, out: &mut [u8]) {
    for (c, v) in row.chunks_exact(8).enumerate() {
        let at = x_block_at(r, c * 8, row.len());
        block8(v, &mut out[at..at + 9]);
    }
}

/// Clear rows `from..to` of an input.
pub fn clear_x_rows(from: usize, to: usize, cols: usize, out: &mut [u8]) {
    for r in from..to {
        for c in (0..cols).step_by(8) {
            let at = x_block_at(r, c, cols);
            out[at..at + 9].fill(0);
        }
    }
}

/// Row `r` of the output, as f32.
pub fn read_y_row(y: &[u8], r: usize, out: &mut [f32]) {
    let n = out.len();
    for (o, b) in out.iter_mut().zip(y[r * n * 2..].chunks_exact(2)) {
        *o = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
    }
}

/// f32 to bf16, rounded down as the NPU's cores do.
pub fn bf16_down(x: f32) -> f32 {
    let u = x.to_bits();
    let cut = u & 0xffff_0000;
    f32::from_bits(if u != cut && x < 0.0 {
        cut + 0x1_0000
    } else {
        cut
    })
}

/// Weight row `r` as the NPU multiplies it: dequantised to bf16, then 8 columns to one exponent,
/// both rounded down.
pub fn unpack_w_row(w: &[u8], r: usize, out: &mut [f32]) {
    let cols = out.len();
    let ri = r % W_ROWS;
    let bf = |b: &[u8]| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
    for (c, o) in out.iter_mut().enumerate() {
        let b = &w[w_block_at(r / W_ROWS, c / W_COLS, cols / W_COLS)..][..W_BLOCK];
        let c = c % W_COLS;
        let at = (c / 32 * W_ROWS + ri) * 2;
        let q = b[1024 + ri / 16 * 2048 + c * 8 + ri % 16 / 2] >> (ri % 2 * 4) & 15;
        *o = bf16_down((q as f32).mul_add(bf(&b[at..]), bf(&b[512 + at..])));
    }
    for v in out.chunks_exact_mut(8) {
        let top = v.iter().map(|x| x.to_bits() >> 23 & 0xff).max().unwrap();
        let step = (top as i32 - 133) as f32;
        let step = step.exp2();
        for x in v {
            *x = (*x / step).floor() * step;
        }
    }
}

/// Row `r` of a packed input.
pub fn unpack_x_row(x: &[u8], r: usize, out: &mut [f32]) {
    let cols = out.len();
    for (c, v) in out.chunks_exact_mut(8).enumerate() {
        let b = &x[x_block_at(r, c * 8, cols)..][..9];
        let step = (b[0] as f32 - 133.0).exp2();
        for (o, q) in v.iter_mut().zip(&b[1..]) {
            *o = *q as i8 as f32 * step;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{dequant_row_nested, quantize_matrix_nested};

    fn noise(n: usize, mut s: u64) -> Vec<f32> {
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s % 20011) as f32 / 10005.5 - 1.0
            })
            .collect()
    }

    #[test]
    fn weights_survive_the_npu_layout() {
        let (rows, cols) = (512, 1024);
        let w = noise(rows * cols, 7);
        let (b, l) = quantize_matrix_nested(&w, rows, cols);
        let mut packed = vec![0u8; w_bytes(rows, cols)];
        let (mut want, mut got) = (vec![0f32; cols], vec![0f32; cols]);
        for refined in [true, false] {
            pack_w(&b, refined.then_some(&l[..]), rows, cols, &mut packed);
            for r in 0..rows {
                let (bb, lb) = (cols / G * BASE_GROUP, cols / G * LOW_GROUP);
                let low = refined.then(|| &l[r * lb..(r + 1) * lb]);
                dequant_row_nested(&b[r * bb..(r + 1) * bb], low, &mut want);
                unpack_w_row(&packed, r, &mut got);
                for (c, (a, g)) in want.iter().zip(&got).enumerate() {
                    // bf16 keeps 8 bits, bfp16 7 below the largest of 8 values (at most 1 here)
                    assert!((a - g).abs() < 0.025, "row {r}, column {c}: {a} vs {g}");
                }
            }
        }
    }

    #[test]
    fn inputs_survive_the_npu_layout() {
        let (rows, cols) = (512, 1024);
        let mut x = noise(rows * cols, 3);
        // rows of very different size, one of zeros
        for (r, row) in x.chunks_exact_mut(cols).enumerate() {
            let k = if r == 5 {
                0.0
            } else {
                10f32.powi(r as i32 % 41 - 20)
            };
            row.iter_mut().for_each(|v| *v *= k);
        }
        let mut packed = vec![0xaa; x_bytes(rows, cols)];
        for (r, row) in x.chunks_exact(cols).enumerate() {
            pack_x_row(row, r, &mut packed);
        }
        let mut got = vec![0f32; cols];
        for (r, row) in x.chunks_exact(cols).enumerate() {
            unpack_x_row(&packed, r, &mut got);
            for (a, g) in row.chunks_exact(8).zip(got.chunks_exact(8)) {
                let top = a.iter().fold(0f32, |m, v| m.max(v.abs()));
                for (a, g) in a.iter().zip(g) {
                    // half a step of 2^-6, or the clamp at 127/128 of the range
                    assert!((a - g).abs() <= top / 63.0, "row {r}: {a} vs {g}");
                }
            }
        }
        clear_x_rows(0, rows, cols, &mut packed);
        assert!(
            packed.iter().all(|&b| b == 0),
            "every byte belongs to a row"
        );
    }
}
