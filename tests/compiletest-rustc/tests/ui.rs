use std::path::{Path, PathBuf};

use ui_test::custom_flags::edition::Edition;
use ui_test::dependencies::DependencyBuilder;
use ui_test::{Config, run_tests};

fn main() -> ui_test::Result<()> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace_dir = manifest_dir.join("../..");

    let mut config = Config::rustc(manifest_dir.join("cases"));

    // Compile cases with ordinary rustc, even if RUSTC selects another compiler.
    config.program.program = "rustc".into();

    // Skip code generation/linking by emitting metadata only and recognize cfg(rislc) to suppress
    // warnings.
    config
        .program
        .args
        .extend(["--emit=metadata".into(), "--check-cfg=cfg(rislc)".into()]);

    // Explicitly set certain environment variables to ensure these tests always compile with
    // regular rustc, even if the parent command was run with different flags.
    config.program.envs = [
        ("RUSTC", "rustc"),
        ("RUSTC_WRAPPER", ""),
        ("RUSTC_WORKSPACE_WRAPPER", ""),
        ("RUSTFLAGS", ""),
        ("CARGO_ENCODED_RUSTFLAGS", ""),
    ]
    .into_iter()
    .map(|(key, value)| (key.into(), Some(value.into())))
    .collect();

    // Keep ui_test artifacts separate from ordinary builds.
    config.out_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace_dir.join("target"))
        .join("ui/rustc");

    // We want to replace all occurrences of the workspace directory with $WORKSPACE in the
    // expected compilation output. There seems to be a quirk where it is actually the parent
    // directory of the first argument that ends up getting replaced by ui_test, so we join
    // `Cargo.toml` onto it.
    config.path_filter(&workspace_dir.join("Cargo.toml"), "$WORKSPACE");

    config.bless_command = Some("cargo xtask run-rustc-compiletests --bless".into());

    // Set the edition to match the workspace edition, otherwise ui_test would default to 2021.
    config
        .comment_defaults
        .base()
        .add_custom("edition", Edition("2024".into()));

    let mut dependencies = DependencyBuilder {
        crate_manifest_path: manifest_dir.join("Cargo.toml"),
        ..DependencyBuilder::default()
    };

    // Build only the library target without updating dependency resolution.
    dependencies
        .program
        .args
        .extend(["--lib".into(), "--locked".into()]);

    // Make sure that we apply the environment variable overrides we set for test case building are
    // also used when building the dependencies.
    dependencies.program.envs = config.program.envs.clone();

    config
        .comment_defaults
        .base()
        .add_custom("dependencies", dependencies);

    run_tests(config)
}
