//! The doc comments in `src/ffi.rs` are copied into the generated C header,
//! so they must use the names the header declares (`wg_` prefix).

const HEADER: &str = include_str!("../include/wordlist_generator.h");

#[test]
fn header_does_not_mention_the_old_batch_type() {
    assert!(
        !HEADER.contains("wg_batch_device_t"),
        "the header declares `struct wg_BatchDevice`, not `wg_batch_device_t`"
    );
}

#[test]
fn header_constants_are_always_prefixed() {
    let unprefixed: Vec<String> = HEADER
        .lines()
        .enumerate()
        .filter(|(_, line)| {
            line.match_indices("WG_")
                .any(|(pos, _)| !line[..pos].ends_with("wg_"))
        })
        .map(|(index, line)| format!("{}: {line}", index + 1))
        .collect();

    assert!(
        unprefixed.is_empty(),
        "`WG_` names without the `wg_` prefix:\n{}",
        unprefixed.join("\n")
    );
}

#[test]
fn header_names_the_built_library() {
    let first_line = HEADER.lines().next().unwrap_or_default();
    assert!(
        first_line.contains("libgpu_scatter_gather"),
        "the first line must name the built library `libgpu_scatter_gather`: {first_line}"
    );
    assert!(
        !HEADER.contains("libwordlist_generator"),
        "the header must not name the library `libwordlist_generator`"
    );
}

/// Without the guard a C++ program looks for mangled names and fails to link
#[test]
fn header_has_a_cpp_linkage_guard() {
    assert!(
        HEADER.contains("#ifdef __cplusplus\nextern \"C\" {"),
        "the header must declare its functions `extern \"C\"` for C++"
    );
}
