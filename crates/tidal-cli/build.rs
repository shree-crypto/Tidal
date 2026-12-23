// SPDX-License-Identifier: AGPL-3.0-only
//! Windows with the `vulkan` feature: load vulkan-1.dll on first use, not at start, so tidal.exe
//! also runs on PCs without a Vulkan driver. The same for the NPU runtime with `npu`.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("msvc") {
        return;
    }
    for (feature, dll) in [
        ("CARGO_FEATURE_VULKAN", "vulkan-1.dll"),
        ("CARGO_FEATURE_NPU", "xrt_coreutil.dll"),
    ] {
        if std::env::var_os(feature).is_some() {
            println!("cargo:rustc-link-arg-bins=/DELAYLOAD:{dll}");
            println!("cargo:rustc-link-arg-bins=delayimp.lib");
        }
    }
}
