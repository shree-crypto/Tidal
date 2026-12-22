// SPDX-License-Identifier: AGPL-3.0-only
//! The NPU's instruction stream for one matrix product: which buffers its DMA engines read and
//! write, in which order. Written after FastFlowLM's `gen_dequant_mm_512` (MIT), in the
//! transaction format of AMD's mlir-aie (Apache-2.0 with LLVM exception).

use super::layout::{w_bytes, x_bytes, STEP};
use super::Call;

/// Core-local addresses of the run-time parameters (input slabs, activation) in the even and odd
/// core rows. They belong to the NPU program in vendor/fastflowlm: another build of it moves
/// them, and a wrong address hangs the NPU.
const PARAMS: [[u32; 2]; 2] = [[53760, 53824], [61952, 62016]];
const TO_NPU: u32 = 1;
const FROM_NPU: u32 = 0;
/// Memory cache hints of the DMA engines.
const CACHE: u32 = 2;
const CACHE_MORE: u32 = 14;

struct Txn {
    words: Vec<u32>,
    ops: u32,
}

/// One DMA transfer between a kernel argument and column `col`.
struct Dma {
    col: usize,
    /// descriptor slot and channel
    slot: u32,
    channel: u32,
    dir: u32,
    /// kernel argument, byte offset, bytes per row
    arg: u32,
    offset: usize,
    bytes: usize,
    /// rows, and bytes from one row to the next (1 row: one straight copy)
    rows: usize,
    pitch: usize,
    cache: u32,
}

impl Txn {
    fn op(&mut self, words: &[u32]) {
        self.words.extend_from_slice(words);
        self.ops += 1;
    }

    fn write(&mut self, col: usize, row: u32, addr: u32, value: u32) {
        self.op(&[
            0,
            0,
            (row << 20) + ((col as u32) << 25) + addr,
            0,
            value,
            24,
        ]);
    }

    fn dma(&mut self, d: Dma) {
        let at = (d.col as u32) << 25;
        let (len, rows, pitch) = (d.bytes as u32 / 4, d.rows as u32, d.pitch as u32 / 4);
        let (d0, d1) = match rows {
            1 => (0, 0),
            _ => (len << 20, (rows << 20) | (pitch - 1)),
        };
        // the buffer descriptor
        self.op(&[
            1,
            0,
            at | (d.slot << 5) | 0x1d000,
            48,
            len * rows,
            0,
            0,
            d0,
            0xc000_0000 | d1,
            d.cache << 24,
            0,
            1 << 25, // valid
        ]);
        // its address: argument `arg` plus an offset
        let mut patch = [0; 12];
        patch[0] = 0x81;
        patch[1] = 48;
        patch[6] = at | (d.slot << 5) | 0x1d004;
        patch[8] = d.arg;
        patch[10] = d.offset as u32;
        self.op(&patch);
        let queue = 0x1d200 + d.channel * 8 + d.dir * 0x10;
        let token = (d.dir == FROM_NPU) as u32;
        if token == 1 {
            // report completion as controller packet 15
            self.op(&[3, 0, queue + at, 0, 15 << 8, 0x1f00, 28]);
        }
        self.write(d.col, 0, queue + 4, d.slot | (token << 31));
    }

    /// Wait until the output of all 8 columns has arrived.
    fn wait(&mut self) {
        for c in [0, 4, 1, 5, 2, 6, 3, 7] {
            self.op(&[0x80, 16, c << 16, 0x10100]);
        }
    }
}

/// Instructions for `call`. The kernel's arguments are Y, X and W, in this order.
pub fn program(call: Call) -> Vec<u32> {
    let Call {
        rows,
        cols_in,
        cols_out,
        w_at,
        silu,
    } = call;
    assert!([rows, cols_in, cols_out]
        .iter()
        .all(|n| *n > 0 && n.is_multiple_of(STEP)));
    let mut t = Txn {
        words: vec![0; 4],
        ops: 0,
    };
    for (parity, [slabs, act]) in PARAMS.iter().enumerate() {
        for row in [2, 4] {
            for col in 0..8 {
                let row = row + parity as u32;
                t.write(col, row, *slabs, (cols_in / STEP) as u32);
                t.write(col, row, *act, silu as u32);
            }
        }
    }
    // a pass is 512 rows x 512 outputs: 4 core rows of 128 rows, 8 columns of 64 outputs
    let passes = cols_out / STEP;
    let w64 = w_bytes(64, cols_in);
    for i in 0..rows / STEP {
        for j in 0..passes {
            let round = i * passes + j;
            // one set of descriptors fills while the other drains
            let set = (round % 2 * 8) as u32;
            for c in 0..4 {
                for (hi, slot) in [(0, 2), (4, 4)] {
                    t.dma(Dma {
                        col: c + hi,
                        slot: slot + set,
                        channel: 1,
                        dir: TO_NPU,
                        arg: 2,
                        offset: w_at + (j * 8 + c + hi) * w64,
                        bytes: w64,
                        rows: 1,
                        pitch: 0,
                        cache: CACHE_MORE,
                    });
                }
                for (hi, slot) in [(0, 0), (4, 3)] {
                    t.dma(Dma {
                        col: c + hi,
                        slot: slot + set,
                        channel: 0,
                        dir: FROM_NPU,
                        arg: 0,
                        offset: 2 * ((i * STEP + c * 128) * cols_out + j * STEP + hi * 64),
                        bytes: 512,
                        rows: 128,
                        pitch: 2 * cols_out,
                        cache: CACHE,
                    });
                }
                t.dma(Dma {
                    col: 2 * c,
                    slot: 1 + set,
                    channel: 0,
                    dir: TO_NPU,
                    arg: 1,
                    offset: (i * 4 + c) * x_bytes(128, cols_in),
                    bytes: x_bytes(128, cols_in),
                    rows: 1,
                    pitch: 0,
                    cache: CACHE,
                });
            }
            if round > 0 {
                t.wait();
            }
        }
    }
    t.wait();
    // header: format 0.1, NPU generation 4 (XDNA 2), 6 rows, 8 columns, 1 row of memory tiles
    t.words[0] = (1 << 8) | (4 << 16) | (6 << 24);
    t.words[1] = 8 | (1 << 8);
    t.words[2] = t.ops;
    t.words[3] = t.words.len() as u32 * 4;
    t.words
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Read the words back: they parse, write every output byte once, and read the whole input
    /// and the whole weight matrix.
    #[test]
    fn program_covers_every_buffer() {
        for (rows, cols_in, cols_out, w_at) in [(512, 2048, 1024, 0), (1024, 1024, 2048, 2_621_440)]
        {
            let p = program(Call {
                rows,
                cols_in,
                cols_out,
                w_at,
                silu: true,
            });
            assert_eq!(p[3] as usize, p.len() * 4);
            let sizes = [
                2 * rows * cols_out,
                x_bytes(rows, cols_in),
                w_at + w_bytes(cols_out, cols_in),
            ];
            let mut hits = sizes.map(|n| vec![0u32; n / 4]);
            let (mut at, mut ops, mut waits) = (4, 0, 0);
            let (mut len, mut row, mut pitch) = (0, 0, 0);
            while at < p.len() {
                let w = &p[at..];
                at += match w[0] {
                    0 => 6,
                    1 => {
                        len = w[4] as usize;
                        (row, pitch) = match w[7] {
                            0 => (len, len),
                            d0 => (d0 as usize >> 20, (w[8] as usize & 0xf_ffff) + 1),
                        };
                        12
                    }
                    3 => 7,
                    0x80 => {
                        waits += 1;
                        4
                    }
                    0x81 => {
                        let start = w[10] as usize / 4;
                        for r in 0..len / row {
                            let from = start + r * pitch;
                            let hit = &mut hits[w[8] as usize][from..from + row];
                            hit.iter_mut().for_each(|h| *h += 1);
                        }
                        12
                    }
                    op => panic!("unknown operation {op}"),
                };
                ops += 1;
            }
            assert_eq!(ops, p[2]);
            let (over, steps) = (cols_out / STEP, rows / STEP);
            assert_eq!(waits, 8 * over * steps, "one wait per transfer to memory");
            assert!(hits[0].iter().all(|h| *h == 1), "output written once");
            assert!(hits[1].iter().all(|h| *h as usize == over), "input");
            let (skipped, w) = hits[2].split_at(w_at / 4);
            assert!(skipped.iter().all(|h| *h == 0));
            assert!(w.iter().all(|h| *h as usize == steps), "weights");
        }
    }
}
