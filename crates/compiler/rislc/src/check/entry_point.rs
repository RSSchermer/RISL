use rustc_hir::def::DefKind;
use rustc_span::def_id::LocalModId;

use crate::context::RislContext;
use crate::hir_ext::FnExt;

pub fn check(cx: &RislContext<'_>) {
    let tcx = cx.tcx();
    let hir_ext = cx.hir_ext();

    for (&def_id, ext) in &hir_ext.fn_ext {
        if !matches!(ext, FnExt::EntryPoint(_)) {
            continue;
        }

        let parent = tcx.local_parent(def_id);
        let in_shader_module = tcx.def_kind(parent) == DefKind::Mod
            && hir_ext
                .mod_ext
                .get(&LocalModId::new_unchecked(parent))
                .is_some_and(|ext| ext.is_shader_module);

        if !in_shader_module {
            tcx.dcx().span_err(
                tcx.def_span(def_id),
                "entry-point functions must be declared directly inside a `shader_module` module",
            );
        }
    }
}
