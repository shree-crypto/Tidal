// SPDX-License-Identifier: AGPL-3.0-only
//! Windows with the `vulkan` feature: load vulkan-1.dll on first use, not at start, so tidal.exe
//! also runs on PCs without a Vulkan driver.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc")
        && std::env::var_os("CARGO_FEATURE_VULKAN").is_some()
    {
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:vulkan-1.dll");
        println!("cargo:rustc-link-arg-bins=delayimp.lib");
    }
}
