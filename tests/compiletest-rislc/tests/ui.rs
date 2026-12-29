use std::path::{Path, PathBuf};

use ui_test::custom_flags::edition::Edition;
use ui_test::dependencies::DependencyBuilder;
use ui_test::{Config, run_tests};

fn main() -> ui_test::Result<()> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace_dir = manifest_dir.join("../..");
    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace_dir.join("target"));

    // These tests are meant to be run via the `run-rislc-compiletests` xtask. This xtask first
    // creates a fresh rislc debug build, then binds the executable path to the `RISLC` environment
    // variable.
    let rislc = std::env::var_os("RISLC")
        .map(PathBuf::from)
        .unwrap_or_else(|| target_dir.join(format!("debug/rislc{}", std::env::consts::EXE_SUFFIX)))
        .canonicalize()?;

    let mut config = Config::rustc(manifest_dir.join("cases"));

    // ui_test probes the executable with -vV without passing the `config.program.args` arguments.
    // Since rislc is a rustc-wrapper, it expects its first argument to be the rustc path.
    // Therefore, we first resolve the host and target with regular rustc, before switching to
    // rislc.
    config.program.program = "rustc".into();
    config.fill_host_and_target()?;

    // Set our fresh rislc debug build as the program now. Note that setting the RUSTC_WRAPPER
    // environment variable to rislc does not work here: RUSTC_WRAPPER is a Cargo parameter, and
    // ui_test does not use cargo to build the fixtures.
    config.program.program = rislc.clone();

    // As mentioned, as rislc is a rustc wrapper, it expects the rustc path as its first argument,
    // before the compiler arguments, so insert it before ui_test's arguments.
    config.program.args.insert(0, "rustc".into());

    // Skip code generation/linking by emitting metadata only and recognize cfg(rislc) to suppress
    // warnings.
    config
        .program
        .args
        .extend(["--emit=metadata".into(), "--check-cfg=cfg(rislc)".into()]);

    // Reset inherited compiler overrides, wrappers, and flags to a controlled baseline.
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

    // Keep ui_test artifacts separate from ordinary build artifacts.
    config.out_dir = target_dir.join("ui/rislc");

    // We want to replace all occurrences of the workspace directory with $WORKSPACE in the
    // expected compilation output. There seems to be a quirk where it is actually the parent
    // directory of the first argument that ends up getting replaced by ui_test, so we join
    // `Cargo.toml` onto it.
    config.path_filter(&workspace_dir.join("Cargo.toml"), "$WORKSPACE");

    config.bless_command = Some("cargo xtask run-rislc-compiletests --bless".into());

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

    // Make sure that the environment variable overrides we set for test case building are also used
    // when building the dependencies.
    dependencies.program.envs = config.program.envs.clone();

    // The dependencies are built via Cargo (rather than by directly invoking the compiler as
    // happens for the fixtures themselves), so we cannot override the `program` with rislc (the
    // `program` is Cargo), but instead use the RUSTC_WRAPPER environment variable to make Cargo
    // use our fresh rislc debug build.
    dependencies
        .program
        .envs
        .push(("RUSTC_WRAPPER".into(), Some(rislc.into_os_string())));

    config
        .comment_defaults
        .base()
        .add_custom("dependencies", dependencies);

    run_tests(config)
}
