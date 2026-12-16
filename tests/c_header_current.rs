//! The committed `include/wordlist_generator.h` must be what cbindgen generates
//! from `src/ffi.rs` and `cbindgen.toml`.
//!
//! `build.rs` regenerates the header only with the `cuda` feature, so a change
//! to `src/ffi.rs` built without that feature (as CI does) would otherwise leave
//! a stale header unnoticed. Regenerate it with `cargo build` (default features).

use std::path::PathBuf;

#[test]
fn committed_header_matches_generated_bindings() {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));

    let config = cbindgen::Config::from_file(crate_dir.join("cbindgen.toml"))
        .expect("Unable to read cbindgen.toml");

    let mut generated = Vec::new();
    cbindgen::Builder::new()
        .with_crate(&crate_dir)
        .with_config(config)
        .generate()
        .expect("Unable to generate bindings")
        .write(&mut generated);

    let committed = std::fs::read(crate_dir.join("include/wordlist_generator.h"))
        .expect("Unable to read include/wordlist_generator.h");

    assert!(
        generated == committed,
        "include/wordlist_generator.h is stale: regenerate it with `cargo build` (default features) and commit it"
    );
}
