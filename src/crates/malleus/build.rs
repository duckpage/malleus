//! Build-time flags for the binary.
//!
//! Three things come from here: the `rpath` the container image needs (`MALLEUS_RPATH=1`, so the binary finds the ROCm
//! libraries copied next to it), the main thread's stack on Windows, and the version it reports (`MALLEUS_BUILD_VERSION`, passed by the image build from
//! the git tag; a plain `cargo build` falls back to the crate version in `Cargo.toml`). The version goes out as a
//! `rustc-env` so `concat!(env!(...))` still works in the `LONG_VERSION` constant.

use std::env;

fn main() {
    println!("cargo:rerun-if-env-changed=MALLEUS_RPATH");
    if env::var("MALLEUS_RPATH").is_ok() {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN/../lib");
    }

    // Windows gives the main thread 1 MiB, Linux 8: the command line alone overflows the smaller one.
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        match env::var("CARGO_CFG_TARGET_ENV").as_deref() {
            Ok("msvc") => println!("cargo:rustc-link-arg-bins=/STACK:8388608"),
            _ => println!("cargo:rustc-link-arg-bins=-Wl,--stack,8388608"),
        }
    }

    let version = env::var("MALLEUS_BUILD_VERSION")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| env::var("CARGO_PKG_VERSION").expect("CARGO_PKG_VERSION"));

    println!("cargo:rustc-env=MALLEUS_BUILD_VERSION={version}");
    println!("cargo:rerun-if-env-changed=MALLEUS_BUILD_VERSION");
}
