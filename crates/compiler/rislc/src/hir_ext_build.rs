use rustc_attr_ir::target::{AssocCtxt, MethodKind, Target};
use rustc_hir::def::{DefKind, Res};
use rustc_hir::intravisit::Visitor;
use rustc_hir::{
    Arm, ExprField, FieldDef, ForeignItem, GenericParam, HirId, Impl, ImplItem, ImplItemKind, Item,
    ItemKind, Param, PatField, Stmt, TraitItem, TraitItemKind, UseKind, UsePath, UseTree, Variant,
    intravisit,
};
use rustc_middle::hir::nested_filter;
use rustc_middle::ty::{self, TyCtxt};
use rustc_span::def_id::{DefId, LocalDefId, LocalModId};
use rustc_span::{ErrorGuaranteed, Span, Spanned, Symbol, respan};

use crate::attr::{
    AttrBlendSrc, AttrInterpolate, Attributes, BuiltinName, InterpolationSamplingName,
    InterpolationTypeName, collect_risl_attributes,
};
use crate::hir_ext::{
    BlendSrc, ConstExt, EntryPoint, EntryPointKind, EnumExt, FieldExt, FnExt, GpuFnExt, HirExt,
    ImplExt, Interpolation, InterpolationSampling, InterpolationType, ModExt, OverrideId, ParamExt,
    ResourceBinding, ShaderIOBinding, ShaderRequest, ShaderRequestKind, StaticExt, StructExt,
    TraitExt, WorkgroupSize,
};

// Modified from a similar function in https://github.com/Rust-GPU/rust-gpu
fn target_from_impl_item(tcx: TyCtxt<'_>, impl_item: &ImplItem<'_>) -> Target {
    let parent_owner_id = tcx.hir_get_parent_item(impl_item.hir_id());
    let containing_item = tcx.hir_expect_item(parent_owner_id.def_id);

    let containing_impl_is_for_trait = match &containing_item.kind {
        ItemKind::Impl(Impl { of_trait, .. }) => of_trait.is_some(),
        _ => unreachable!("parent of an ImplItem must be an Impl"),
    };

    let assoc_ctxt = AssocCtxt::Impl {
        of_trait: containing_impl_is_for_trait,
    };

    match impl_item.kind {
        ImplItemKind::Const(..) => Target::AssocConst(assoc_ctxt),
        ImplItemKind::Fn(..) => {
            if containing_impl_is_for_trait {
                Target::Method(MethodKind::TraitImpl)
            } else {
                Target::Method(MethodKind::Inherent)
            }
        }
        ImplItemKind::Type(..) => Target::AssocTy(assoc_ctxt),
    }
}

fn try_resolve_use_path_to_mod_id<'tcx>(
    tcx: TyCtxt<'tcx>,
    path: &'tcx UsePath<'tcx>,
) -> Result<DefId, ErrorGuaranteed> {
    if let Some(Res::Def(DefKind::Mod, id)) = path.res.type_ns {
        return Ok(id);
    }

    Err(tcx
        .sess
        .dcx()
        .err("expected a `use` statement that points to a shader module"))
}

fn try_build_shader_request<'tcx>(
    tcx: TyCtxt<'tcx>,
    path: &'tcx UsePath<'tcx>,
    request_id: Symbol,
    kind: ShaderRequestKind,
) -> Result<ShaderRequest, ErrorGuaranteed> {
    let shader_mod = try_resolve_use_path_to_mod_id(tcx, path)?;

    Ok(ShaderRequest {
        shader_mod,
        span: path.span,
        request_id,
        kind,
    })
}

fn try_blend_src_from_attr(
    tcx: TyCtxt<'_>,
    attr: &AttrBlendSrc,
) -> Result<Spanned<BlendSrc>, ErrorGuaranteed> {
    let value = match attr.blend_src {
        0 => BlendSrc::Zero,
        1 => BlendSrc::One,
        _ => {
            return Err(tcx.dcx().span_err(
                attr.span,
                "the value of a `blend_src` attribute must be either `0` or `1`",
            ));
        }
    };

    Ok(respan(attr.span, value))
}

fn interpolation_type_from_name(name: InterpolationTypeName) -> InterpolationType {
    match name {
        InterpolationTypeName::Perspective => InterpolationType::Perspective,
        InterpolationTypeName::Linear => InterpolationType::Linear,
        InterpolationTypeName::Flat => InterpolationType::Flat,
    }
}

fn interpolation_sampling_from_name(name: InterpolationSamplingName) -> InterpolationSampling {
    match name {
        InterpolationSamplingName::Center => InterpolationSampling::Center,
        InterpolationSamplingName::Centroid => InterpolationSampling::Centroid,
        InterpolationSamplingName::Sample => InterpolationSampling::Sample,
        InterpolationSamplingName::First => InterpolationSampling::First,
        InterpolationSamplingName::Either => InterpolationSampling::Either,
    }
}

fn interpolation_from_attr(attr: &AttrInterpolate) -> Interpolation {
    Interpolation {
        tpe: interpolation_type_from_name(attr.type_name),
        sampling: attr.sampling_name.map(interpolation_sampling_from_name),
        span: attr.span,
    }
}

fn try_maybe_shader_io_binding(
    tcx: TyCtxt<'_>,
    attrs: &Attributes,
    span: Span,
) -> Result<Option<ShaderIOBinding>, ErrorGuaranteed> {
    if attrs.location.is_some() && attrs.builtin.is_some() {
        return Err(tcx.dcx().span_err(
            span,
            "the `location` and `builtin` attributes are mutually exclusive",
        ));
    }

    let has_builtin_position_attr = attrs
        .builtin
        .as_ref()
        .map(|b| b.is_position())
        .unwrap_or(false);

    if attrs.invariant.is_some() && !has_builtin_position_attr {
        return Err(tcx.dcx().span_err(
            span,
            "the `invariant` attribute requires the presence of a `#[builtin(position)]` attribute",
        ));
    }

    if attrs.interpolate.is_some() && attrs.location.is_none() {
        return Err(tcx.dcx().span_err(
            span,
            "the `interpolate` attribute requires the presence of a `location` attribute",
        ));
    }

    if attrs.blend_src.is_some() && attrs.location.is_none() {
        return Err(tcx.dcx().span_err(
            span,
            "the `blend_src` attribute requires the presence of a `location` attribute",
        ));
    }

    if let Some(location) = &attrs.location {
        let blend_src = attrs
            .blend_src
            .as_ref()
            .map(|a| try_blend_src_from_attr(tcx, a))
            .transpose()?;
        let interpolation = attrs.interpolate.as_ref().map(interpolation_from_attr);

        return Ok(Some(ShaderIOBinding::Location {
            location: respan(location.span, location.location),
            blend_src,
            interpolation,
        }));
    }

    Ok(attrs.builtin.as_ref().map(|attr| match attr.builtin_name {
        BuiltinName::VertexIndex => ShaderIOBinding::VertexIndex,
        BuiltinName::InstanceIndex => ShaderIOBinding::InstanceIndex,
        BuiltinName::Position => ShaderIOBinding::Position {
            invariant: attrs.invariant.as_ref().map(|a| a.span),
        },
        BuiltinName::FrontFacing => ShaderIOBinding::FrontFacing,
        BuiltinName::FragDepth => ShaderIOBinding::FragDepth,
        BuiltinName::SampleIndex => ShaderIOBinding::SampleIndex,
        BuiltinName::SampleMask => ShaderIOBinding::SampleMask,
        BuiltinName::LocalInvocationId => ShaderIOBinding::LocalInvocationId,
        BuiltinName::LocalInvocationIndex => ShaderIOBinding::LocalInvocationIndex,
        BuiltinName::GlobalInvocationId => ShaderIOBinding::GlobalInvocationId,
        BuiltinName::GlobalInvocationIndex => ShaderIOBinding::GlobalInvocationIndex,
        BuiltinName::WorkgroupId => ShaderIOBinding::WorkgroupId,
        BuiltinName::NumWorkgroups => ShaderIOBinding::NumWorkgroups,
    }))
}

pub struct Locator<'a, 'tcx> {
    tcx: TyCtxt<'tcx>,
    hir_ext: &'a mut HirExt,
}

impl<'a, 'tcx> Locator<'a, 'tcx> {
    fn visit_item_const(&mut self, item: &Item<'tcx>, attrs: &Attributes) {
        if let Some(attr) = &attrs.override_id
            && attrs.override_.is_none()
        {
            self.tcx.dcx().span_err(
                attr.span,
                "`id` attributes may only be declared on overridable constants",
            );

            return;
        }

        if let Some(attr) = &attrs.override_required
            && attrs.override_.is_none()
        {
            // `override_required` attributes are not declared by the user, but added in the macro
            // expansion stage, so this would indicate a bug the macro(s).
            self.tcx.dcx().span_bug(
                attr.span,
                "`override_required` attributes may only be declared on overridable constants",
            );
        }

        if attrs.override_.is_some() {
            if let Some(id_attr) = &attrs.override_id {
                self.hir_ext.const_ext.insert(
                    item.item_id(),
                    ConstExt {
                        id: OverrideId {
                            value: id_attr.override_id,
                            span: id_attr.span,
                        },
                        required: attrs.override_required.is_some(),
                    },
                );
            } else {
                self.tcx.dcx().span_err(
                    item.span,
                    "overridable constants must specify an `id` attribute",
                );
            }
        }
    }

    fn visit_item_static(&mut self, item: &Item<'tcx>, attrs: &Attributes) {
        let count = [attrs.resource.is_some(), attrs.workgroup_shared.is_some()]
            .into_iter()
            .filter(|v| *v)
            .count();

        if count > 1 {
            self.tcx.dcx().span_err(
                item.span,
                "the `resource` and `workgroup_shared` attributes are mutually exclusive",
            );

            return;
        }

        if let Some(attr) = attrs.resource.as_ref() {
            let ty = self.tcx.type_of(item.owner_id).instantiate_identity();
            let ty = self
                .tcx
                .normalize_erasing_regions(ty::TypingEnv::fully_monomorphized(), ty);

            let resource_binding = ResourceBinding {
                group: attr.group,
                binding: attr.binding,
                span: attr.span,
            };

            let static_ext = if let ty::Adt(def, _) = ty.kind()
                && self
                    .tcx
                    .is_diagnostic_item(Symbol::intern("risl_uniform"), def.did())
            {
                StaticExt::Uniform(resource_binding)
            } else if let ty::Adt(def, _) = ty.kind()
                && self
                    .tcx
                    .is_diagnostic_item(Symbol::intern("risl_storage"), def.did())
            {
                StaticExt::Storage(resource_binding)
            } else if let ty::Adt(def, _) = ty.kind()
                && self
                    .tcx
                    .is_diagnostic_item(Symbol::intern("risl_storage_mut"), def.did())
            {
                StaticExt::StorageMut(resource_binding)
            } else {
                let (_, _, ty, _) = item.expect_static();
                self.tcx.dcx().span_err(
                    ty.span,
                    "a resource static must have type `Uniform<T>`, `Storage<T>`, or \
                    `StorageMut<T>`",
                );

                return;
            };

            self.hir_ext.static_ext.insert(item.item_id(), static_ext);
        } else if attrs.workgroup_shared.is_some() {
            let ty = self.tcx.type_of(item.owner_id).instantiate_identity();
            let ty = self
                .tcx
                .normalize_erasing_regions(ty::TypingEnv::fully_monomorphized(), ty);

            if let ty::Adt(def, _) = ty.kind()
                && self
                    .tcx
                    .is_diagnostic_item(Symbol::intern("risl_workgroup"), def.did())
            {
                self.hir_ext
                    .static_ext
                    .insert(item.item_id(), StaticExt::Workgroup);
            } else {
                let (_, _, ty, _) = item.expect_static();

                self.tcx
                    .dcx()
                    .span_err(ty.span, "a workgroup static must have type `Workgroup<T>`");
            }
        }
    }

    fn visit_item_fn(&mut self, item: &Item<'tcx>, attrs: &Attributes) {
        if let Some(attr) = &attrs.workgroup_size
            && attrs.compute.is_none()
        {
            self.tcx.dcx().span_err(
                attr.span,
                "the `workgroup_size` attribute can only be used on `compute` entry-points",
            );
        }

        let count = [
            attrs.gpu.is_some(),
            attrs.compute.is_some(),
            attrs.vertex.is_some(),
            attrs.fragment.is_some(),
        ]
        .into_iter()
        .filter(|v| *v)
        .count();

        if count > 1 {
            self.tcx.dcx().span_err(
                item.span,
                "the `gpu`, `compute`, `vertex` and `fragment` attributes are mutually exclusive",
            );

            return;
        }

        let def_id = item.owner_id.def_id;

        if attrs.gpu.is_some() {
            let core_shim_for = attrs.core_shim.as_ref().map(|a| a.target);

            self.hir_ext
                .fn_ext
                .insert(def_id, FnExt::GpuFn(GpuFnExt { core_shim_for }));
        }

        if attrs.vertex.is_some() {
            self.hir_ext.fn_ext.insert(
                def_id,
                EntryPoint {
                    name: item.expect_fn().0.name,
                    kind: EntryPointKind::Vertex,
                }
                .into(),
            );
        }

        if attrs.fragment.is_some() {
            self.hir_ext.fn_ext.insert(
                def_id,
                EntryPoint {
                    name: item.expect_fn().0.name,
                    kind: EntryPointKind::Fragment,
                }
                .into(),
            );
        }

        if let Some(attr) = &attrs.compute {
            let workgroup_size = attrs
                .workgroup_size
                .as_ref()
                .map(|attr| WorkgroupSize {
                    x: attr.workgroup_size.0,
                    y: attr.workgroup_size.1,
                    z: attr.workgroup_size.2,
                    span: attr.span,
                })
                .unwrap_or(WorkgroupSize {
                    x: 1,
                    y: 1,
                    z: 1,
                    span: attr.span,
                });

            self.hir_ext.fn_ext.insert(
                def_id,
                EntryPoint {
                    name: item.expect_fn().0.name,
                    kind: EntryPointKind::Compute(workgroup_size),
                }
                .into(),
            );
        }
    }

    fn visit_item_mod(&mut self, item: &Item<'tcx>, attrs: &Attributes) {
        if attrs.shader_module.is_some() {
            let id = LocalModId::new_unchecked(item.owner_id.def_id);

            self.hir_ext.mod_ext.insert(
                id,
                ModExt {
                    is_shader_module: true,
                },
            );
        }
    }

    fn visit_item_struct(&mut self, item: &Item<'tcx>, attrs: &Attributes) {
        if attrs.gpu.is_some() {
            self.hir_ext.struct_ext.insert(item.item_id(), StructExt {});
        }
    }

    fn visit_item_enum(&mut self, item: &Item<'tcx>, attrs: &Attributes) {
        if attrs.gpu.is_some() {
            self.hir_ext.enum_ext.insert(item.item_id(), EnumExt {});
        }
    }

    fn visit_item_trait(&mut self, item: &Item<'tcx>, attrs: &Attributes) {
        if attrs.gpu.is_some() {
            let core_shim_for = attrs.core_shim.as_ref().map(|s| s.target);

            self.hir_ext
                .trait_ext
                .insert(item.item_id(), TraitExt { core_shim_for });
        }
    }

    fn visit_item_impl(&mut self, item: &Item<'tcx>, attrs: &Attributes) {
        if attrs.gpu.is_some() {
            self.hir_ext.impl_ext.insert(item.item_id(), ImplExt {});
        }
    }

    fn visit_impl_item_fn(&mut self, impl_item: &ImplItem<'tcx>, attrs: &Attributes) {
        if let Some(core_shim) = &attrs.core_shim {
            self.hir_ext.impl_fn_ext.insert(
                impl_item.hir_id(),
                GpuFnExt {
                    core_shim_for: Some(core_shim.target),
                },
            );
        }
    }

    fn visit_trait_item_fn(&mut self, trait_item: &TraitItem<'tcx>, attrs: &Attributes) {
        if let Some(core_shim) = &attrs.core_shim {
            self.hir_ext.impl_fn_ext.insert(
                trait_item.hir_id(),
                GpuFnExt {
                    core_shim_for: Some(core_shim.target),
                },
            );
        }
    }
}

impl<'a, 'tcx> Visitor<'tcx> for Locator<'a, 'tcx> {
    type NestedFilter = nested_filter::OnlyBodies;

    fn maybe_tcx(&mut self) -> Self::MaybeTyCtxt {
        self.tcx
    }

    fn visit_item(&mut self, item: &'tcx Item<'tcx>) {
        let attrs = self.tcx.hir_attrs(item.hir_id());
        let attrs = collect_risl_attributes(self.tcx, attrs);

        attrs.check_target(self.tcx, &Target::from(item));

        match &item.kind {
            ItemKind::Static(..) => self.visit_item_static(item, &attrs),
            ItemKind::Const(..) => self.visit_item_const(item, &attrs),
            ItemKind::Fn { .. } => self.visit_item_fn(item, &attrs),
            ItemKind::Mod(..) => self.visit_item_mod(item, &attrs),
            ItemKind::Struct(..) => self.visit_item_struct(item, &attrs),
            ItemKind::Enum(..) => self.visit_item_enum(item, &attrs),
            ItemKind::Trait { .. } => self.visit_item_trait(item, &attrs),
            ItemKind::Impl(_) => self.visit_item_impl(item, &attrs),
            _ => (),
        }

        intravisit::walk_item(self, item)
    }

    fn visit_impl_item(&mut self, impl_item: &'tcx ImplItem<'tcx>) {
        let attrs = self.tcx.hir_attrs(impl_item.hir_id());
        let attrs = collect_risl_attributes(self.tcx, attrs);
        let target = target_from_impl_item(self.tcx, impl_item);

        attrs.check_target(self.tcx, &target);

        match &impl_item.kind {
            ImplItemKind::Fn(..) => {
                self.visit_impl_item_fn(impl_item, &attrs);
            }
            _ => (),
        }
    }

    fn visit_trait_item(&mut self, trait_item: &'tcx TraitItem<'tcx>) -> Self::Result {
        let attrs = self.tcx.hir_attrs(trait_item.hir_id());
        let attrs = collect_risl_attributes(self.tcx, attrs);
        let target = Target::from(trait_item);

        attrs.check_target(self.tcx, &target);

        match &trait_item.kind {
            TraitItemKind::Fn(..) => {
                self.visit_trait_item_fn(trait_item, &attrs);
            }
            _ => (),
        }
    }

    fn visit_use(
        &mut self,
        tree: &'tcx UseTree<'tcx>,
        hir_id: HirId,
        _def_id: LocalDefId,
    ) -> Self::Result {
        let attrs = self.tcx.hir_attrs(hir_id);
        let attrs = collect_risl_attributes(self.tcx, attrs);

        attrs.check_target(self.tcx, &Target::Use);

        if matches!(tree.kind, UseKind::Single(_) | UseKind::Glob) {
            if let Some(attr) = &attrs.shader_wgsl {
                if let Ok(request) = try_build_shader_request(
                    self.tcx,
                    tree.prefix,
                    attr.request_id,
                    ShaderRequestKind::Wgsl,
                ) {
                    self.hir_ext.shader_requests.push(request);
                }
            }

            if let Some(attr) = &attrs.shader_module_interface {
                if let Ok(request) = try_build_shader_request(
                    self.tcx,
                    tree.prefix,
                    attr.request_id,
                    ShaderRequestKind::ShaderModuleInterface,
                ) {
                    self.hir_ext.shader_requests.push(request);
                }
            }
        }

        intravisit::walk_use(self, tree, hir_id)
    }

    fn visit_param(&mut self, param: &'tcx Param<'tcx>) {
        let span = param.span.with_lo(param.pat.span.lo());
        let attrs = self.tcx.hir_attrs(param.hir_id);
        let attrs = collect_risl_attributes(self.tcx, attrs);

        attrs.check_target(self.tcx, &Target::Param);

        if let Ok(shader_io_binding) = try_maybe_shader_io_binding(self.tcx, &attrs, span) {
            self.hir_ext
                .param_ext
                .insert(param.hir_id, ParamExt { shader_io_binding });
        }

        intravisit::walk_param(self, param)
    }

    fn visit_field_def(&mut self, s: &'tcx FieldDef<'tcx>) {
        let attrs = self.tcx.hir_attrs(s.hir_id);
        let attrs = collect_risl_attributes(self.tcx, attrs);

        attrs.check_target(self.tcx, &Target::Field);

        if let Ok(shader_io_binding) = try_maybe_shader_io_binding(self.tcx, &attrs, s.span) {
            self.hir_ext
                .field_ext
                .insert(s.def_id, FieldExt { shader_io_binding });
        }

        intravisit::walk_field_def(self, s)
    }

    fn visit_generic_param(&mut self, p: &'tcx GenericParam<'tcx>) {
        let attrs = self.tcx.hir_attrs(p.hir_id);
        let attrs = collect_risl_attributes(self.tcx, attrs);

        attrs.check_target(self.tcx, &Target::from(p));

        intravisit::walk_generic_param(self, p)
    }

    // Visit all remaining node types that can be attribute targets to ensure we emit errors for
    // missplaced attributes.
    fn visit_expr_field(&mut self, field: &'tcx ExprField<'tcx>) {
        let attrs = self.tcx.hir_attrs(field.hir_id);
        let attrs = collect_risl_attributes(self.tcx, attrs);

        attrs.check_target(self.tcx, &Target::ExprField);

        intravisit::walk_expr_field(self, field)
    }

    fn visit_arm(&mut self, a: &'tcx Arm<'tcx>) {
        let attrs = self.tcx.hir_attrs(a.hir_id);
        let attrs = collect_risl_attributes(self.tcx, attrs);

        attrs.check_target(self.tcx, &Target::Arm);

        intravisit::walk_arm(self, a)
    }

    fn visit_pat_field(&mut self, f: &'tcx PatField<'tcx>) {
        let attrs = self.tcx.hir_attrs(f.hir_id);
        let attrs = collect_risl_attributes(self.tcx, attrs);

        attrs.check_target(self.tcx, &Target::PatField);

        intravisit::walk_pat_field(self, f)
    }

    fn visit_variant(&mut self, v: &'tcx Variant<'tcx>) {
        let attrs = self.tcx.hir_attrs(v.hir_id);
        let attrs = collect_risl_attributes(self.tcx, attrs);

        attrs.check_target(self.tcx, &Target::Variant);

        intravisit::walk_variant(self, v)
    }

    fn visit_stmt(&mut self, s: &'tcx Stmt<'tcx>) {
        let attrs = self.tcx.hir_attrs(s.hir_id);
        let attrs = collect_risl_attributes(self.tcx, attrs);

        attrs.check_target(self.tcx, &Target::Statement);

        intravisit::walk_stmt(self, s)
    }

    fn visit_foreign_item(&mut self, i: &'tcx ForeignItem<'tcx>) -> Self::Result {
        let attrs = self.tcx.hir_attrs(i.hir_id());
        let attrs = collect_risl_attributes(self.tcx, attrs);

        attrs.check_target(self.tcx, &Target::from(i));

        intravisit::walk_foreign_item(self, i)
    }
}

pub fn build(tcx: TyCtxt<'_>) -> HirExt {
    let mut hir_ext = HirExt::new();
    let mut locator = Locator {
        tcx,
        hir_ext: &mut hir_ext,
    };

    tcx.hir_visit_all_item_likes_in_crate(&mut locator);

    tcx.dcx().abort_if_errors();

    hir_ext
}
