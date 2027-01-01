use rustc_hir::intravisit::{self, Visitor};
use rustc_hir::{Item, ItemKind, Mod};
use rustc_middle::hir::nested_filter;
use rustc_middle::ty::TyCtxt;
use rustc_span::Span;
use rustc_span::def_id::LocalModId;

use crate::context::RislContext;

pub fn check(cx: &RislContext<'_>) {
    cx.tcx().hir_walk_toplevel_module(&mut ShaderModuleVisitor {
        cx,
        shader_module: None,
    });
}

struct ShaderModuleVisitor<'cx, 'tcx> {
    cx: &'cx RislContext<'tcx>,
    shader_module: Option<LocalModId>,
}

impl<'tcx> Visitor<'tcx> for ShaderModuleVisitor<'_, 'tcx> {
    type NestedFilter = nested_filter::All;

    fn maybe_tcx(&mut self) -> TyCtxt<'tcx> {
        self.cx.tcx()
    }

    fn visit_item(&mut self, item: &'tcx Item<'tcx>) {
        if self.shader_module.is_some() {
            check_shader_module_item(self.cx, item);
        }

        intravisit::walk_item(self, item);
    }

    fn visit_mod(&mut self, module: &'tcx Mod<'tcx>, _span: Span, mod_id: LocalModId) {
        let previous_shader_module = self.shader_module;

        if self
            .cx
            .hir_ext()
            .mod_ext
            .get(&mod_id)
            .is_some_and(|ext| ext.is_shader_module)
        {
            if self.shader_module.is_some() {
                self.cx.tcx().dcx().span_err(
                    self.cx.tcx().def_span(mod_id),
                    "shader modules must not be nested inside other shader modules",
                );
            }

            self.shader_module = Some(mod_id);
        }

        intravisit::walk_mod(self, module);

        self.shader_module = previous_shader_module;
    }
}

fn check_shader_module_item(cx: &RislContext<'_>, item: &Item<'_>) {
    let message = match item.kind {
        ItemKind::Union(..) => "shader modules must not contain `union` items",
        ItemKind::ForeignMod { .. } => "shader modules must not contain `extern` blocks",
        _ => return,
    };

    cx.tcx()
        .dcx()
        .span_err(cx.tcx().def_span(item.owner_id.def_id), message);
}
