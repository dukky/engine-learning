//! macOS: compiles the Swift + Metal parts (system frameworks only) next to the binary.
use std::process::Command;
fn main() {
    println!("cargo:rerun-if-changed=bench.swift");
    println!("cargo:rerun-if-env-changed=GPU_OUT");
    let Ok(out) = std::env::var("GPU_OUT") else { return };
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    let s = Command::new("swiftc").args(["-O", "-swift-version", "5", "bench.swift", "-o"]).arg(format!("{out}/gpu-bench")).status().unwrap();
    assert!(s.success());
}
