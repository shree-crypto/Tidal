// SPDX-License-Identifier: AGPL-3.0-only
//! Power- and heat-aware SSD budget (technique 8). Tidal's decode never waits on the SSD, so the
//! per-token refinement budget is a free control knob: lowering it costs some quality, never
//! speed. This module turns the laptop's power source and the SSD's temperature into a scale
//! for that budget: on battery the budget shrinks, and as the NVMe drive heats from a soft limit
//! to a hard limit it falls linearly to a floor (by default zero, i.e. base planes only), which
//! keeps the drive out of thermal throttling instead of letting it throttle mid-answer.
//!
//! Builds on GreenDynaMix (thermal-aware precision switching on GPUs) and MNN-AECS (energy-aware
//! decoding on phones); the difference is the control target, the SSD read budget of a
//! resident-base engine, which changes quality but not speed.
//!
//! Readings: Linux from `/sys/class/power_supply` and the `nvme` hwmon sensor; Windows from
//! `GetSystemPowerStatus` (power source only; no SSD temperature yet). Untested on a real
//! laptop: the cloud VM has neither a battery nor an NVMe sensor. `TIDAL_FAKE_BATTERY=1|0` and
//! `TIDAL_FAKE_SSD_TEMP=<celsius>` override the readings for tests and demos.

/// How readings map to a budget scale.
#[derive(Clone, Debug)]
pub struct PowerCfg {
    /// Budget multiplier while on battery.
    pub battery_scale: f64,
    /// SSD temperature (°C) where the budget starts to fall.
    pub temp_soft: f32,
    /// SSD temperature (°C) where the budget reaches `min_scale`.
    pub temp_hard: f32,
    /// Smallest multiplier from heat (0: no refinement reads at or above `temp_hard`).
    pub min_scale: f64,
}

impl Default for PowerCfg {
    fn default() -> Self {
        Self {
            battery_scale: 0.5,
            temp_soft: 65.0,
            temp_hard: 75.0,
            min_scale: 0.0,
        }
    }
}

/// One reading; `None` means the machine does not report it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PowerReading {
    /// True on battery, false on mains, None with no battery (desktop, VM) or unknown.
    pub on_battery: Option<bool>,
    /// Hottest NVMe composite temperature in °C.
    pub ssd_temp_c: Option<f32>,
}

/// Budget multiplier for a reading, in `[min(min_scale, battery_scale), 1]`.
///
/// ```
/// use tidal_core::power::{scale, PowerCfg, PowerReading};
/// let c = PowerCfg::default();
/// assert_eq!(scale(&PowerReading::default(), &c), 1.0);
/// let hot = PowerReading { on_battery: Some(false), ssd_temp_c: Some(70.0) };
/// assert!((scale(&hot, &c) - 0.5).abs() < 1e-9);
/// ```
pub fn scale(r: &PowerReading, c: &PowerCfg) -> f64 {
    let mut s = 1.0;
    if r.on_battery == Some(true) {
        s *= c.battery_scale.clamp(0.0, 1.0);
    }
    if let Some(t) = r.ssd_temp_c {
        let span = (c.temp_hard - c.temp_soft).max(0.1);
        let x = ((t - c.temp_soft) / span).clamp(0.0, 1.0) as f64;
        let min = c.min_scale.clamp(0.0, 1.0);
        s *= 1.0 - x * (1.0 - min);
    }
    s
}

/// Read the power source and SSD temperature now.
pub fn read() -> PowerReading {
    let mut r = read_os();
    if let Ok(v) = std::env::var("TIDAL_FAKE_BATTERY") {
        r.on_battery = Some(v == "1");
    }
    if let Some(t) = std::env::var("TIDAL_FAKE_SSD_TEMP")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        r.ssd_temp_c = Some(t);
    }
    r
}

#[cfg(target_os = "linux")]
fn read_os() -> PowerReading {
    use std::fs::read_to_string;
    let rd = |p: std::path::PathBuf| read_to_string(p).ok().map(|s| s.trim().to_string());
    let mut battery = false;
    let mut mains_online = false;
    if let Ok(d) = std::fs::read_dir("/sys/class/power_supply") {
        for e in d.flatten() {
            match rd(e.path().join("type")).as_deref() {
                Some("Battery") => battery = true,
                Some("Mains") | Some("USB") => {
                    mains_online |= rd(e.path().join("online")).as_deref() == Some("1")
                }
                _ => {}
            }
        }
    }
    let mut temp: Option<f32> = None;
    if let Ok(d) = std::fs::read_dir("/sys/class/hwmon") {
        for e in d.flatten() {
            if rd(e.path().join("name")).as_deref() != Some("nvme") {
                continue;
            }
            // temp1 is the drive's composite temperature, in millidegrees
            if let Some(t) = rd(e.path().join("temp1_input")).and_then(|v| v.parse::<f32>().ok()) {
                let c = t / 1000.0;
                temp = Some(temp.map_or(c, |m| m.max(c)));
            }
        }
    }
    PowerReading {
        on_battery: battery.then_some(!mains_online),
        ssd_temp_c: temp,
    }
}

#[cfg(windows)]
fn read_os() -> PowerReading {
    #[repr(C)]
    #[derive(Default)]
    struct SystemPowerStatus {
        ac_line_status: u8,
        battery_flag: u8,
        battery_life_percent: u8,
        system_status_flag: u8,
        battery_life_time: u32,
        battery_full_life_time: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetSystemPowerStatus(status: *mut SystemPowerStatus) -> i32;
    }
    let mut s = SystemPowerStatus::default();
    // SAFETY: GetSystemPowerStatus writes one SYSTEM_POWER_STATUS (layout above) to the pointer.
    let ok = unsafe { GetSystemPowerStatus(&mut s) } != 0;
    // battery_flag 128: no system battery; ac_line_status 255: unknown
    let on_battery = if !ok || s.battery_flag == 128 || s.ac_line_status == 255 {
        None
    } else {
        Some(s.ac_line_status == 0)
    };
    PowerReading {
        on_battery,
        ssd_temp_c: None,
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
fn read_os() -> PowerReading {
    PowerReading::default()
}

/// Re-reads the machine every `every` tokens and scales a base budget.
pub struct Governor {
    /// Mapping from readings to a scale.
    pub cfg: PowerCfg,
    /// Budget at scale 1 (bytes per token).
    pub base: usize,
    /// Tokens between readings.
    pub every: u64,
    seen: u64,
    /// Latest reading and its scale.
    pub last: (PowerReading, f64),
    /// Readings taken.
    pub reads: u64,
}

impl Governor {
    /// A governor for `base` bytes per token that reads the machine every `every` tokens.
    pub fn new(cfg: PowerCfg, base: usize, every: u64) -> Self {
        let r = read();
        let s = scale(&r, &cfg);
        Self {
            cfg,
            base,
            every: every.max(1),
            seen: 0,
            last: (r, s),
            reads: 1,
        }
    }
    /// Count `tokens` more tokens and return the budget to use now.
    pub fn budget(&mut self, tokens: u64) -> usize {
        self.seen += tokens;
        if self.seen >= self.every {
            self.seen = 0;
            let r = read();
            self.last = (r, scale(&r, &self.cfg));
            self.reads += 1;
        }
        (self.base as f64 * self.last.1) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_follows_power_and_heat() {
        let c = PowerCfg::default();
        let r = |b, t| PowerReading {
            on_battery: b,
            ssd_temp_c: t,
        };
        assert_eq!(scale(&r(None, None), &c), 1.0);
        assert_eq!(scale(&r(Some(false), Some(40.0)), &c), 1.0);
        assert_eq!(scale(&r(Some(true), None), &c), 0.5);
        assert_eq!(scale(&r(Some(false), Some(75.0)), &c), 0.0);
        assert_eq!(scale(&r(Some(false), Some(90.0)), &c), 0.0);
        assert!((scale(&r(Some(true), Some(67.5)), &c) - 0.375).abs() < 1e-9);
        let floor = PowerCfg {
            min_scale: 0.2,
            ..c
        };
        assert!((scale(&r(None, Some(80.0)), &floor) - 0.2).abs() < 1e-9);
    }

    #[test]
    fn governor_rereads_on_schedule() {
        let mut g = Governor::new(PowerCfg::default(), 1000, 4);
        let first = g.reads;
        for _ in 0..3 {
            g.budget(1);
        }
        assert_eq!(g.reads, first);
        g.budget(1);
        assert_eq!(g.reads, first + 1);
    }
}
