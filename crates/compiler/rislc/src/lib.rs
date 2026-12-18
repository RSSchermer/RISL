#![feature(
    assert_matches,
    if_let_guard,
    impl_trait_in_assoc_type,
    once_cell_get_mut,
    rustc_private,
    trait_alias
)]
#![allow(unused_variables)]

extern crate core;
extern crate rustc_abi;
extern crate rustc_ast;
extern crate rustc_attr_ir;
extern crate rustc_codegen_ssa;
extern crate rustc_data_structures;
extern crate rustc_driver;
extern crate rustc_errors;
extern crate rustc_hir;
extern crate rustc_index;
extern crate rustc_interface;
extern crate rustc_macros;
extern crate rustc_metadata;
extern crate rustc_middle;
extern crate rustc_monomorphize;
extern crate rustc_public;
extern crate rustc_public_bridge;
extern crate rustc_session;
extern crate rustc_span;
extern crate rustc_structures;
extern crate rustc_target;
extern crate thin_vec;

mod abi;
mod artifact;
mod attr;
mod check;
mod codegen;
mod compiler;
mod context;
mod core_shim;
mod hir_ext;
mod hir_ext_build;
mod monomorphize;
mod slir_build;
mod stable_cg;
mod task_execution;

use std::process::ExitCode;

use rustc_driver::{args, catch_with_exit_code, init_rustc_env_logger};
use rustc_session::EarlyDiagCtxt;
use rustc_session::output::ErrorOutputType;

pub fn run() -> ExitCode {
    // SAFETY: connect to inherited jobserver descriptors before initializing rustc.
    let ecx = unsafe { task_execution::ExecutionContext::from_env() };
    let early_dcx = EarlyDiagCtxt::new(ErrorOutputType::default());

    init_rustc_env_logger(&early_dcx);

    let args = args::raw_args(&early_dcx).into_iter().skip(1).collect();

    catch_with_exit_code(|| {
        compiler::run(args, &ecx);
    })
}
