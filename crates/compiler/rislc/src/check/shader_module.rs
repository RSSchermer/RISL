use rustc_hir::def::DefKind;
use rustc_span::def_id::LocalModId;

use crate::context::RislContext;

pub fn check(cx: &RislContext<'_>) {
    for (&mod_id, ext) in &cx.hir_ext().mod_ext {
        if ext.is_shader_module {
            check_not_nested(cx, mod_id);
        }
    }
}

fn check_not_nested(cx: &RislContext<'_>, mod_id: LocalModId) {
    let tcx = cx.tcx();
    let hir_ext = cx.hir_ext();

    let mut def_id = mod_id.to_local_def_id();

    while let Some(parent) = tcx.opt_local_parent(def_id) {
        if tcx.def_kind(parent) == DefKind::Mod
            && hir_ext
                .mod_ext
                .get(&LocalModId::new_unchecked(parent))
                .is_some_and(|ext| ext.is_shader_module)
        {
            tcx.dcx().span_err(
                tcx.def_span(mod_id),
                "shader modules must not be nested inside other shader modules",
            );

            break;
        }

        def_id = parent;
    }
}
