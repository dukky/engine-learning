//! macOS: compiles the Swift + Metal parts (system frameworks only) next to the binary.
use std::process::Command;
fn main() {
    println!("cargo:rerun-if-changed=bench.swift");
    println!("cargo:rerun-if-changed=geval.swift");
    println!("cargo:rerun-if-env-changed=GPU_OUT");
    let Ok(out) = std::env::var("GPU_OUT") else { return };
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    let run = |args: &[&str]| assert!(Command::new("swiftc").args(["-O", "-swift-version", "5"]).args(args).status().unwrap().success());
    run(&["bench.swift", "-o", &format!("{out}/gpu-bench")]);
    run(&["-emit-library", "-module-name", "geval", "geval.swift", "-o", &format!("{out}/libgeval.dylib")]);
}
