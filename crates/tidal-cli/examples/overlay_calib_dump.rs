// SPDX-License-Identifier: AGPL-3.0-only
//! Dump the overlay calibration sums (gate^2-weighted squared inputs per expert column, f32,
//! layer-major, hidden then inter per expert) for `docs/results/overlay/offline.py`:
//! `cargo run --release -p tidal-cli --example overlay_calib_dump -- PACK CALIB.txt TOKENS sx2.f32`
use std::io::Write;
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::Path::new(&a[1]);
    let tk = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let text = std::fs::read_to_string(&a[2])?;
    let mut ids = tk.encode(text, false).unwrap().get_ids().to_vec();
    ids.truncate(a[3].parse()?);
    let mut m = tidal_core::model::Model::load(dir, 4_000_000_000, 4, true)?;
    let c = tidal_core::overlay::calibrate(&mut m, &ids, 512);
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[4])?);
    let w = m.cfg.hidden + m.cfg.inter;
    for e in &c {
        for j in 0..w {
            let v = if e.sx2.is_empty() {
                0f32
            } else {
                e.sx2[j] as f32
            };
            f.write_all(&v.to_le_bytes())?;
        }
    }
    Ok(())
}
