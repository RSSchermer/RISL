use rustc_hir::def::DefKind;
use rustc_span::def_id::{LocalDefId, LocalModId};

use crate::context::RislContext;
use crate::hir_ext::StaticExt;

pub fn check(cx: &RislContext<'_>) {
    for (item_id, ext) in &cx.hir_ext().static_ext {
        check_parent_is_shader_module(cx, item_id.owner_id.def_id, ext);
    }
}

fn check_parent_is_shader_module(cx: &RislContext<'_>, def_id: LocalDefId, ext: &StaticExt) {
    let tcx = cx.tcx();
    let hir_ext = cx.hir_ext();
    let parent = tcx.local_parent(def_id);
    let in_shader_module = tcx.def_kind(parent) == DefKind::Mod
        && hir_ext
            .mod_ext
            .get(&LocalModId::new_unchecked(parent))
            .is_some_and(|ext| ext.is_shader_module);

    if !in_shader_module {
        let message = match ext {
            StaticExt::Uniform(_) | StaticExt::Storage(_) | StaticExt::StorageMut(_) => {
                "resource statics must be declared directly inside a `shader_module` module"
            }
            StaticExt::Workgroup => {
                "workgroup-shared statics must be declared directly inside a `shader_module` module"
            }
        };

        tcx.dcx().span_err(tcx.def_span(def_id), message);
    }
}
