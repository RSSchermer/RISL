mod entry_point;
mod resource_payload;
mod shader_module;
mod static_item;

use crate::context::RislContext;

/// Runs semantic validation passes after HIR extension construction and before code generation.
///
/// Register additional passes here. Each pass reads the completed context and emits diagnostics;
/// only abort after all passes have run, so independent errors can be reported together.
pub fn validate(cx: &RislContext<'_>) {
    entry_point::check(cx);
    shader_module::check(cx);
    static_item::check(cx);

    cx.tcx().dcx().abort_if_errors();
}
