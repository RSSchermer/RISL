use std::collections::hash_map::Entry;

use rustc_hash::FxHashMap;
use rustc_hir::def::DefKind;
use rustc_span::Span;
use rustc_span::def_id::{LocalDefId, LocalModId};

use super::resource_payload;
use crate::context::RislContext;
use crate::hir_ext::{ResourceBinding, StaticExt};

pub fn check(cx: &RislContext<'_>) {
    let mut resource_bindings = FxHashMap::default();

    for (item_id, ext) in &cx.hir_ext().static_ext {
        let def_id = item_id.owner_id.def_id;

        if check_parent_is_shader_module(cx, def_id, ext) {
            match ext {
                StaticExt::Uniform(binding)
                | StaticExt::Storage(binding)
                | StaticExt::StorageMut(binding) => {
                    check_unique_resource_binding(cx, def_id, binding, &mut resource_bindings);
                }
                StaticExt::Workgroup => {}
            }

            match ext {
                StaticExt::Uniform(_) => resource_payload::check_uniform(cx, def_id),
                StaticExt::Storage(_) => resource_payload::check_storage(cx, def_id),
                StaticExt::StorageMut(_) => resource_payload::check_storage_mut(cx, def_id),
                StaticExt::Workgroup => {}
            }
        }
    }
}

fn check_parent_is_shader_module(
    cx: &RislContext<'_>,
    def_id: LocalDefId,
    ext: &StaticExt,
) -> bool {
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

    in_shader_module
}

fn check_unique_resource_binding(
    cx: &RislContext<'_>,
    def_id: LocalDefId,
    binding: &ResourceBinding,
    resource_bindings: &mut FxHashMap<(LocalDefId, u32, u32), Span>,
) {
    let tcx = cx.tcx();
    let key = (tcx.local_parent(def_id), binding.group, binding.binding);
    let span = binding.span.source_callsite();

    match resource_bindings.entry(key) {
        Entry::Occupied(first) => {
            let mut diagnostic = tcx.dcx().struct_span_err(
                span,
                format!(
                    "resource binding (group = {}, binding = {}) is already used in this shader \
                    module",
                    binding.group, binding.binding,
                ),
            );
            diagnostic.span_label(*first.get(), "first use of this resource binding");
            diagnostic.emit();
        }
        Entry::Vacant(entry) => {
            entry.insert(span);
        }
    }
}
