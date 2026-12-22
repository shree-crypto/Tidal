// SPDX-License-Identifier: AGPL-3.0-only
// y[t][r] = W[r] . x[t] for one matrix in Tidal's nested 4-bit format, dequantised on the fly.
// Base plane per group of 64 weights: f16 scale, f16 min, 16 bytes of 2-bit high codes (5 words).
// Low plane per group: 16 bytes of 2-bit low codes (4 words). Byte j holds codes j, j+16, j+32,
// j+48 at bit offsets 0, 2, 4, 6. Full weight = m + (4*hi + lo)*s; base-only = m + (4*hi + 1.5)*s.

struct Params {
    rows: u32,
    cols: u32,
    n: u32,
    base_off: u32, // in words
    low_off: u32,  // in words
    has_low: u32,
    x_off: u32,    // in floats
    y_off: u32,    // in floats
}

@group(0) @binding(0) var<storage, read> base: array<u32>;
@group(0) @binding(1) var<storage, read> low: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

@compute @workgroup_size(64, 1, 1)
fn matmul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    let t = gid.y;
    if (r >= p.rows || t >= p.n) {
        return;
    }
    let groups = p.cols / 64u;
    let brow = p.base_off + r * groups * 5u;
    let lrow = p.low_off + r * groups * 4u;
    let xrow = p.x_off + t * p.cols;
    var acc = 0.0;
    for (var g = 0u; g < groups; g = g + 1u) {
        let sm = unpack2x16float(base[brow + g * 5u]);
        let s = sm.x;
        let m = sm.y;
        var part = 0.0;
        var xs = 0.0;
        for (var w = 0u; w < 4u; w = w + 1u) {
            let hw = base[brow + g * 5u + 1u + w];
            var lw = 0u;
            if (p.has_low != 0u) {
                lw = low[lrow + g * 4u + w];
            }
            for (var b = 0u; b < 4u; b = b + 1u) {
                let j = w * 4u + b;
                let hb = (hw >> (8u * b)) & 255u;
                let lb = (lw >> (8u * b)) & 255u;
                for (var k = 0u; k < 4u; k = k + 1u) {
                    let hi = f32((hb >> (2u * k)) & 3u);
                    var q = 4.0 * hi + 1.5;
                    if (p.has_low != 0u) {
                        q = 4.0 * hi + f32((lb >> (2u * k)) & 3u);
                    }
                    let xv = x[xrow + g * 64u + j + 16u * k];
                    part = part + q * xv;
                    xs = xs + xv;
                }
            }
        }
        acc = acc + s * part + m * xs;
    }
    y[p.y_off + t * p.rows + r] = acc;
}

// h = silu(g) * u, with g at [x_off, x_off + len) and u right after it; result over g.
@compute @workgroup_size(64, 1, 1)
fn silu_mul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let len = p.rows; // number of elements in g
    if (i >= len) {
        return;
    }
    let gv = y[p.x_off + i];
    let uv = y[p.x_off + len + i];
    y[p.x_off + i] = gv / (1.0 + exp(-gv)) * uv;
}
