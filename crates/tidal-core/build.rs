// SPDX-License-Identifier: AGPL-3.0-only
//! Builds the vendored llama.cpp/ggml quantization kernels (vendor/ggml, MIT) when the
//! `ggml` feature is on. The AVX2 file is only called after a runtime CPU check.
fn main() {
    println!("cargo:rerun-if-changed=csrc/ggml_shim.c");
    println!("cargo:rerun-if-changed=../../vendor/ggml");
    println!("cargo:rerun-if-changed=csrc/pjrt_shim.c");
    // PJRT accelerator plugins (TPU, Trainium/Inferentia): Linux, loaded with dlopen at run time
    if std::env::var_os("CARGO_FEATURE_PJRT").is_some()
        && std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
    {
        cc::Build::new()
            .file("csrc/pjrt_shim.c")
            .include("../../vendor/pjrt")
            .flag_if_supported("-std=gnu11")
            .warnings(false)
            .compile("tidal_pjrt");
        println!("cargo:rustc-link-lib=dl");
    }
    println!("cargo:rerun-if-changed=csrc/hf3fs_shim.c");
    if std::env::var_os("CARGO_FEATURE_HF3FS").is_some()
        && std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
    {
        cc::Build::new()
            .file("csrc/hf3fs_shim.c")
            .include("../../vendor/3fs")
            .flag_if_supported("-std=gnu11")
            .warnings(false)
            .compile("tidal_hf3fs");
        println!("cargo:rustc-link-lib=dl");
    }
    if std::env::var_os("CARGO_FEATURE_GGML").is_none() {
        return;
    }
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let v = std::path::Path::new("../../vendor/ggml");
    let common = |b: &mut cc::Build| {
        b.include(v.join("include"))
            .include(v.join("src"))
            .include(v.join("src/ggml-cpu"))
            .define("GGML_USE_CPU", None)
            .define("_GNU_SOURCE", None)
            .opt_level(3)
            .warnings(false)
            .flag_if_supported("-std=gnu11");
    };
    // portable part: reference quantizers + generic kernels + our shim
    let mut b = cc::Build::new();
    common(&mut b);
    b.file(v.join("src/ggml-quants.c"))
        .file(v.join("src/ggml-cpu/quants.c"))
        .file("csrc/ggml_shim.c");
    b.compile("tidal_ggml_base");
    // SIMD part (x86-64 only for now)
    let mut s = cc::Build::new();
    common(&mut s);
    let msvc = std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    if arch == "x86_64" {
        if msvc {
            // MSVC: /arch:AVX2 also turns on FMA, F16C and BMI2 code generation
            s.flag("/arch:AVX2");
        } else {
            s.flag("-mavx2").flag("-mfma").flag("-mf16c").flag("-mbmi2");
        }
        s.file(v.join("src/ggml-cpu/arch/x86/quants.c"));
        println!("cargo:rustc-cfg=tidal_ggml_simd");
    } else {
        s.file("csrc/ggml_nosimd.c");
    }
    s.compile("tidal_ggml_simd");
    println!("cargo:rustc-check-cfg=cfg(tidal_ggml_simd)");
}
