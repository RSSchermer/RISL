use rustc_macros::Diagnostic;
use rustc_span::{Span, Symbol};

#[derive(Diagnostic)]
#[diag("reached the recursion limit while instantiating `{$instance}`")]
pub(crate) struct RecursionLimit {
    #[primary_span]
    pub span: Span,
    pub instance: String,
    #[note("`{$def_path_str}` defined here")]
    pub def_span: Span,
    pub def_path_str: String,
}

#[derive(Diagnostic)]
#[diag("the above error was encountered while instantiating `{$kind} {$instance}`")]
pub(crate) struct EncounteredErrorWhileInstantiating {
    #[primary_span]
    pub span: Span,
    pub kind: &'static str,
    pub instance: String,
}

#[derive(Diagnostic)]
#[diag("missing optimized MIR for `{$instance}` in the crate `{$crate_name}`")]
pub(crate) struct NoOptimizedMir {
    #[note(
        "missing optimized MIR for this item (was the crate `{$crate_name}` compiled with `--emit=metadata`?)"
    )]
    pub span: Span,
    pub crate_name: Symbol,
    pub instance: String,
}
