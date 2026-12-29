use anyhow::Result;
use clap::Parser;
use xshell::{Shell, cmd};

#[derive(Parser)]
#[command(author, version, about, long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(clap::Subcommand)]
enum Commands {
    /// Runs behavioral tests
    RunBehavioralTests {
        /// The list of features to run
        #[arg(short, long, value_delimiter = ',')]
        features: Vec<String>,
    },
    /// Runs ordinary-Rust compilation-failure tests
    RunRustcCompiletests {
        /// Only run cases whose paths contain this text
        filter: Option<String>,
        /// Update expected diagnostics (review changes before committing)
        #[arg(long)]
        bless: bool,
    },
    /// Rebuilds rislc and runs RISL compilation-failure tests
    RunRislcCompiletests {
        /// Only run cases whose paths contain this text
        filter: Option<String>,
        /// Update expected diagnostics (review changes before committing)
        #[arg(long)]
        bless: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let sh = Shell::new()?;

    match &cli.command {
        Commands::RunBehavioralTests { features } => run_behavioral_tests(&sh, features),
        Commands::RunRustcCompiletests { filter, bless } => {
            run_rustc_compiletests(&sh, filter.as_deref(), *bless)
        }
        Commands::RunRislcCompiletests { filter, bless } => {
            run_rislc_compiletests(&sh, filter.as_deref(), *bless)
        }
    }
}

fn run_behavioral_tests(sh: &Shell, features: &[String]) -> Result<()> {
    println!("Recompiling rislc to ensure it is up to date with the current source...");
    cmd!(sh, "cargo build --bin=rislc")
        .env("RUSTFLAGS", "-Awarnings")
        .run()?;

    println!("Running behavioral tests...");

    let mut cargo_test = cmd!(sh, "cargo test --package=behavioral-tests");

    if features.is_empty() {
        cargo_test = cargo_test.arg("--all-features");
    } else {
        cargo_test = cargo_test.arg("--features").arg(features.join(","));
    }

    cargo_test
        .env("RUSTFLAGS", "-Awarnings")
        .env("RUST_BACKTRACE", "full")
        .env("RUSTC_WRAPPER", "target/debug/rislc")
        .run()?;

    Ok(())
}

fn run_rustc_compiletests(sh: &Shell, filter: Option<&str>, bless: bool) -> Result<()> {
    let mut cargo_test = cmd!(sh, "cargo test --package=compiletest-rustc --test=ui --");

    if let Some(filter) = filter {
        cargo_test = cargo_test.arg(filter);
    }

    if bless {
        cargo_test = cargo_test.arg("--bless");
    }

    cargo_test
        .env("RUSTC", "rustc")
        .env("RUSTC_WRAPPER", "")
        .env("RUSTC_WORKSPACE_WRAPPER", "")
        .env("RUSTFLAGS", "")
        .env("CARGO_ENCODED_RUSTFLAGS", "")
        .run()?;

    Ok(())
}

fn run_rislc_compiletests(sh: &Shell, filter: Option<&str>, bless: bool) -> Result<()> {
    let workspace_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap();
    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| workspace_dir.join("target"));
    let target_dir = sh.current_dir().join(target_dir);

    println!("Recompiling rislc to ensure it is up to date with the current source...");
    cmd!(
        sh,
        "cargo build --package=rislc --bin=rislc --target-dir {target_dir}"
    )
    .env("RUSTC", "rustc")
    .env("RUSTC_WRAPPER", "")
    .env("RUSTC_WORKSPACE_WRAPPER", "")
    .env("RUSTFLAGS", "-Awarnings")
    .env("CARGO_ENCODED_RUSTFLAGS", "")
    .run()?;

    let rislc = target_dir.join(format!("debug/rislc{}", std::env::consts::EXE_SUFFIX));
    let mut cargo_test = cmd!(sh, "cargo test --package=compiletest-rislc --test=ui --");

    if let Some(filter) = filter {
        cargo_test = cargo_test.arg(filter);
    }

    if bless {
        cargo_test = cargo_test.arg("--bless");
    }

    // Compile the runner with ordinary Rust; it wraps only fixture dependency builds with rislc.
    cargo_test
        .env("RISLC", rislc)
        // Cargo runs the test in its package directory, so preserve an absolute target path.
        .env("CARGO_TARGET_DIR", target_dir)
        .env("RUSTC", "rustc")
        .env("RUSTC_WRAPPER", "")
        .env("RUSTC_WORKSPACE_WRAPPER", "")
        .env("RUSTFLAGS", "")
        .env("CARGO_ENCODED_RUSTFLAGS", "")
        .run()?;

    Ok(())
}
