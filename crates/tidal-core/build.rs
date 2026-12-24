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
    build_npu();
    if std::env::var_os("CARGO_FEATURE_GGML").is_none() {
        return;
    }
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let v = std::path::Path::new("../../vendor/ggml");
    let full = std::env::var_os("CARGO_FEATURE_GGML_GPU").is_some();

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
    // (with a GPU backend, ggml-quants.c and the symbols the shim stubs come from libggml-base)
    let mut b = cc::Build::new();
    common(&mut b);
    if full {
        b.define("TIDAL_FULL_GGML", None)
            .file("csrc/ggml_gpu.c")
            .file("csrc/ggml_graph.c");
    } else {
        b.file(v.join("src/ggml-quants.c"));
    }
    b.file(v.join("src/ggml-cpu/quants.c"))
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
    // after our own archives, so the linker resolves their references into ggml-base
    if full {
        build_ggml_gpu(v);
    }
}

/// Build ggml (core + Vulkan and/or CUDA backend) with CMake, as llama.cpp does, and link it.
/// The CPU backend is left out: Tidal has its own CPU kernels and compiles ggml's quant kernels
/// itself (above), so nothing is defined twice.
fn build_ggml_gpu(v: &std::path::Path) {
    let vulkan = std::env::var_os("CARGO_FEATURE_VULKAN").is_some();
    let cuda = std::env::var_os("CARGO_FEATURE_CUDA").is_some();
    let target = std::env::var("TARGET").unwrap_or_default();
    let windows = target.contains("windows");
    let msvc = target.contains("msvc");
    let dir = std::fs::canonicalize(v).expect("vendor/ggml");
    // Windows canonical paths start with \\?\, which CMake's ExternalProject cannot use
    let dir = match dir.to_str().and_then(|d| d.strip_prefix(r"\\?\")) {
        Some(d) => std::path::PathBuf::from(d),
        None => dir,
    };
    println!("cargo:rerun-if-changed=csrc/ggml_gpu.c");
    println!("cargo:rerun-if-changed=csrc/ggml_graph.c");
    println!("cargo:rerun-if-env-changed=GGML_VULKAN_SHADERC_SOURCE_DIR");
    println!("cargo:rerun-if-env-changed=TIDAL_CUDA_ARCH");
    let mut c = cmake::Config::new("csrc/ggml-gpu");
    c.define("TIDAL_GGML_DIR", &dir)
        .define("GGML_CPU", "OFF")
        .define("GGML_NATIVE", "OFF")
        .define("GGML_OPENMP", "OFF")
        .define("GGML_BACKEND_DL", "OFF")
        .define("GGML_CCACHE", "OFF")
        .define("BUILD_SHARED_LIBS", "OFF")
        .profile("Release")
        .build_target("ggml");
    let crt = std::env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    if msvc && crt.split(',').any(|f| f == "crt-static") {
        // ggml and Shaderc default to the DLL runtime, which would not link with the static one
        c.define("CMAKE_MSVC_RUNTIME_LIBRARY", "MultiThreaded")
            .define("CMAKE_POLICY_DEFAULT_CMP0091", "NEW");
    }
    if vulkan {
        c.define("GGML_VULKAN", "ON");
        // offline builds: a local Shaderc checkout (utils/git-sync-deps) instead of a download
        if let Ok(d) = std::env::var("GGML_VULKAN_SHADERC_SOURCE_DIR") {
            c.define("GGML_VULKAN_SHADERC_SOURCE_DIR", d);
        }
    }
    println!("cargo:rerun-if-env-changed=GGML_CUDA_CCCL_VERSION");
    if cuda {
        // CUDA toolkits older than 13.5 need a newer CCCL, as in llama.cpp's own CI
        if let Ok(v) = std::env::var("GGML_CUDA_CCCL_VERSION") {
            c.define("GGML_CUDA_CCCL_VERSION", v);
        }
        // NCCL (multi-GPU collectives) would add a link dependency Tidal does not need
        c.define("GGML_CUDA_NCCL", "OFF");
        // llama.cpp's own CMakeLists turns CUDA graphs on; ggml alone leaves them off, and then
        // every kernel of a token is launched one by one and recorded work is never replayed
        c.define("GGML_CUDA_GRAPHS", "ON");
        c.define("GGML_CUDA", "ON").define(
            "CMAKE_CUDA_ARCHITECTURES",
            std::env::var("TIDAL_CUDA_ARCH").unwrap_or_else(|_| "75;86;89".into()),
        );
    }
    let out = c.build().join("build");
    // single-config generators put libraries in the directory, multi-config (MSVC) in Release/
    for sub in [
        "ggml/src",
        "ggml/src/ggml-vulkan",
        "ggml/src/ggml-cuda",
        "vk-shaderc/lib",
    ] {
        println!("cargo:rustc-link-search=native={}", out.join(sub).display());
        println!(
            "cargo:rustc-link-search=native={}",
            out.join(sub).join("Release").display()
        );
    }
    println!("cargo:rustc-link-lib=static=ggml");
    if vulkan {
        println!("cargo:rustc-link-lib=static=ggml-vulkan");
        println!("cargo:rustc-link-lib=static=shaderc_combined");
        if windows {
            if let Ok(sdk) = std::env::var("VULKAN_SDK") {
                println!("cargo:rustc-link-search=native={sdk}/Lib");
            }
            println!("cargo:rustc-link-lib=vulkan-1");
        } else {
            println!("cargo:rustc-link-lib=vulkan");
        }
    }
    if cuda {
        println!("cargo:rustc-link-lib=static=ggml-cuda");
        if let Ok(p) = std::env::var("CUDA_PATH") {
            println!("cargo:rustc-link-search=native={p}/lib64");
            println!("cargo:rustc-link-search=native={p}/lib/x64");
        }
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
        // libcuda comes with the driver; the toolkit's stub lets machines without one link
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64/stubs");
        for l in ["cudart", "cublas", "cublasLt", "cuda"] {
            println!("cargo:rustc-link-lib={l}");
        }
    }
    println!("cargo:rustc-link-lib=static=ggml-base");
    if !msvc {
        println!("cargo:rustc-link-lib=stdc++");
    }
}

/// The shim over AMD's NPU runtime (Windows). `xrt_coreutil.dll` comes with the NPU driver, so
/// only an import library is made here, and the DLL is loaded on first use.
fn build_npu() {
    println!("cargo:rerun-if-changed=csrc/npu_xrt.cpp");
    println!("cargo:rerun-if-changed=../../vendor/xrt");
    let target = std::env::var("TARGET").unwrap_or_default();
    if std::env::var_os("CARGO_FEATURE_NPU").is_none() || !target.ends_with("windows-msvc") {
        return;
    }
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .flag("/EHsc")
        // MSVC otherwise reports C++98 and XRT's headers then want Boost
        .flag("/Zc:__cplusplus")
        .define("NOMINMAX", None)
        .file("csrc/npu_xrt.cpp")
        .include("../../vendor/xrt/include")
        .warnings(false)
        .compile("tidal_npu");
    let out = std::env::var("OUT_DIR").unwrap();
    let made = cc::windows_registry::find(&target, "lib.exe")
        .expect("lib.exe of Visual Studio")
        .args([
            "/nologo",
            "/machine:x64",
            "/def:../../vendor/xrt/xrt_coreutil.def",
        ])
        .arg(format!("/out:{out}/xrt_coreutil.lib"))
        .status();
    assert!(made.is_ok_and(|s| s.success()), "lib.exe failed");
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-lib=xrt_coreutil");
    println!("cargo:rustc-link-arg=/DELAYLOAD:xrt_coreutil.dll");
    println!("cargo:rustc-link-arg=delayimp.lib");
}
