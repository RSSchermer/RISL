use rustc_ast::ast;
use rustc_ast::token::Delimiter;
use rustc_attr_ir::target::{MethodKind, Target};
use rustc_attr_ir::{AttrArgs, AttrItem, Attribute};
use rustc_middle::ty::TyCtxt;
use rustc_span::{ErrorGuaranteed, Span, Symbol};
use thin_vec::ThinVec;

use crate::compiler::ATTRIBUTE_NAMESPACE;

trait Attr: Sized {
    fn try_from_ast(tcx: TyCtxt<'_>, attr: &AttrItem) -> Result<Option<Self>, ErrorGuaranteed>;

    fn valid_target(&self, target: &Target) -> bool;

    fn report_invalid_target(&self, tcx: TyCtxt<'_>, span: Span) {
        tcx.dcx()
            .span_err(span, "not a valid location for this attribute");
    }
}

fn is_risl_attribute(attr: &AttrItem) -> bool {
    attr.path
        .segments
        .first()
        .map(|segment| segment.as_str() == ATTRIBUTE_NAMESPACE)
        .unwrap_or(false)
}

/// Helper for testing that an attribute matches an expected name.
///
/// Assumes that we've already verified that the first segment matches the [ATTRIBUTE_NAMESPACE]
/// (with [is_risl_attribute]).
fn attr_matches_name(attr: &AttrItem, name: &str) -> bool {
    attr.path.segments[1].as_str() == name
}

fn meta_item_list(attr: &AttrItem) -> Option<ThinVec<ast::MetaItemInner>> {
    if let AttrArgs::Delimited(args) = &attr.args
        && args.delim == Delimiter::Parenthesis
    {
        ast::MetaItemKind::list_from_tokens(&args.tokens)
    } else {
        None
    }
}

fn expect_u32(tcx: TyCtxt<'_>, item: &ast::MetaItemInner) -> Result<u32, ErrorGuaranteed> {
    let v = item.lit().and_then(|lit| {
        if let ast::LitKind::Int(n, _) = &lit.kind {
            u32::try_from(n.get()).ok()
        } else {
            None
        }
    });

    v.ok_or_else(|| {
        tcx.sess
            .dcx()
            .span_err(item.span(), "expected an unsigned 32-bit integer literal")
    })
}

fn expect_string(tcx: TyCtxt<'_>, item: &ast::MetaItemInner) -> Result<Symbol, ErrorGuaranteed> {
    let v = item.lit().and_then(|lit| {
        if let ast::LitKind::Str(n, _) = &lit.kind {
            Some(*n)
        } else {
            None
        }
    });

    v.ok_or_else(|| {
        tcx.sess
            .dcx()
            .span_err(item.span(), "expected a string literal")
    })
}

macro_rules! impl_attr_from_ast_no_args {
    ($T:ident, $name:literal) => {
        fn try_from_ast(tcx: TyCtxt<'_>, attr: &AttrItem) -> Result<Option<Self>, ErrorGuaranteed> {
            if attr_matches_name(attr, $name) {
                if !matches!(attr.args, AttrArgs::Empty) {
                    Err(tcx.dcx().span_err(
                        attr.span,
                        format!("`{}` attribute does not take any arguments", $name),
                    ))
                } else {
                    Ok(Some($T { span: attr.span }))
                }
            } else {
                Ok(None)
            }
        }
    };
}

macro_rules! impl_entry_point_attr {
    ($T:ident, $name:literal) => {
        impl Attr for $T {
            impl_attr_from_ast_no_args!($T, $name);

            fn valid_target(&self, target: &Target) -> bool {
                matches!(target, Target::Fn)
            }

            fn report_invalid_target(&self, tcx: TyCtxt<'_>, span: Span) {
                let mut diagnostic = tcx.dcx().struct_span_err(
                    span,
                    concat!(
                        "the `",
                        $name,
                        "` attribute can only be applied to free functions"
                    ),
                );
                diagnostic.note("entry points cannot be declared in `impl` or `trait` blocks");
                diagnostic.emit();
            }
        }
    };
}

macro_rules! impl_attr_from_ast_single_int_arg {
    ($T:ident, $field:ident, $name:literal) => {
        fn try_from_ast(tcx: TyCtxt<'_>, attr: &AttrItem) -> Result<Option<Self>, ErrorGuaranteed> {
            if attr_matches_name(attr, $name) {
                if let Some(meta_item_list) = meta_item_list(attr)
                    && meta_item_list.len() == 1
                {
                    return Ok(Some($T {
                        $field: expect_u32(tcx, &meta_item_list[0])?,
                        span: attr.span,
                    }));
                }

                Err(tcx.dcx().span_err(
                    attr.span,
                    format!("`{}` attribute expected one argument", $name),
                ))
            } else {
                Ok(None)
            }
        }
    };
}

macro_rules! impl_attr_from_ast_single_string_arg {
    ($T:ident, $field:ident, $name:literal) => {
        fn try_from_ast(tcx: TyCtxt<'_>, attr: &AttrItem) -> Result<Option<Self>, ErrorGuaranteed> {
            if attr_matches_name(attr, $name) {
                if let Some(meta_item_list) = meta_item_list(attr)
                    && meta_item_list.len() == 1
                {
                    return Ok(Some($T {
                        $field: expect_string(tcx, &meta_item_list[0])?,
                        span: attr.span,
                    }));
                }

                Err(tcx.dcx().span_err(
                    attr.span,
                    format!("`{}` attribute expected one argument", $name),
                ))
            } else {
                Ok(None)
            }
        }
    };
}

/// Decorates requests for a compiled shader made with the [risl::shader::shader_wgsl] macro.
#[derive(Debug)]
pub struct AttrShaderWgsl {
    pub request_id: Symbol,
    pub span: Span,
}

impl Attr for AttrShaderWgsl {
    impl_attr_from_ast_single_string_arg!(AttrShaderWgsl, request_id, "shader_wgsl");

    fn valid_target(&self, target: &Target) -> bool {
        match target {
            Target::Use => true,
            _ => false,
        }
    }
}

/// Decorates requests for a compiled shader made with the [risl::shader::shader_module_interface]
/// macro.
#[derive(Debug)]
pub struct AttrShaderModuleInterface {
    pub request_id: Symbol,
    pub span: Span,
}

impl Attr for AttrShaderModuleInterface {
    impl_attr_from_ast_single_string_arg!(
        AttrShaderModuleInterface,
        request_id,
        "shader_module_interface"
    );

    fn valid_target(&self, target: &Target) -> bool {
        match target {
            Target::Use => true,
            _ => false,
        }
    }
}

/// Decorates `mod` items that describe a shader module.
///
/// See also [risl::shader_module].
#[derive(Debug)]
pub struct AttrShaderModule {
    pub span: Span,
}

impl Attr for AttrShaderModule {
    impl_attr_from_ast_no_args!(AttrShaderModule, "shader_module");

    fn valid_target(&self, target: &Target) -> bool {
        match target {
            Target::Mod => true,
            _ => false,
        }
    }
}

/// Decorates `fn` or `impl` items to indicate that the function(s) are GPU compatible.
///
/// See also [risl::gpu].
#[derive(Debug)]
pub struct AttrGpu {
    pub span: Span,
}

impl Attr for AttrGpu {
    impl_attr_from_ast_no_args!(AttrGpu, "gpu");

    fn valid_target(&self, target: &Target) -> bool {
        match target {
            Target::Fn
            | Target::Method(_)
            | Target::Trait
            | Target::Impl { .. }
            | Target::Struct
            | Target::Enum => true,
            _ => false,
        }
    }
}

/// Decorates `fn` items, `fn` impl-items or `fn` trait-items to indicate that the function is a
/// shim implementation for a whitelisted function in Rust's `core` library.
///
/// The [target] field identifies the `core` function that is being shimmed.
#[derive(Debug)]
pub struct AttrCoreShim {
    pub target: Symbol,
    pub span: Span,
}

impl Attr for AttrCoreShim {
    impl_attr_from_ast_single_string_arg!(AttrCoreShim, target, "core_shim");

    fn valid_target(&self, target: &Target) -> bool {
        // Functions that have a body
        match target {
            Target::Fn
            | Target::Method(MethodKind::Inherent)
            | Target::Method(MethodKind::TraitImpl)
            | Target::Trait => true,
            Target::Method(MethodKind::Trait { body }) => *body,
            _ => false,
        }
    }
}

/// Decorates "uniform" and "storage" resource bindings on `static` items (that must be owned by a
/// `mod` with the `#[shader_module]` attribute).
#[derive(Debug)]
pub struct AttrResource {
    pub group: u32,
    pub binding: u32,
    pub span: Span,
}

impl Attr for AttrResource {
    fn try_from_ast(tcx: TyCtxt<'_>, attr: &AttrItem) -> Result<Option<Self>, ErrorGuaranteed> {
        if attr_matches_name(attr, "resource") {
            if let Some(meta_item_list) = meta_item_list(attr)
                && meta_item_list.len() == 2
            {
                return Ok(Some(AttrResource {
                    group: expect_u32(tcx, &meta_item_list[0])?,
                    binding: expect_u32(tcx, &meta_item_list[1])?,
                    span: attr.span,
                }));
            }

            Err(tcx
                .dcx()
                .span_err(attr.span, "`resource` attribute expected two arguments"))
        } else {
            Ok(None)
        }
    }

    fn valid_target(&self, target: &Target) -> bool {
        match target {
            Target::Static => true,
            _ => false,
        }
    }
}

/// Decorates workgroup-shared `static` items (that must be owned by a `mod` with the
/// `#[shader_module]` attribute).
#[derive(Debug)]
pub struct AttrWorkgroupShared {
    pub span: Span,
}

impl Attr for AttrWorkgroupShared {
    impl_attr_from_ast_no_args!(AttrWorkgroupShared, "workgroup_shared");

    fn valid_target(&self, target: &Target) -> bool {
        match target {
            Target::Static => true,
            _ => false,
        }
    }
}

/// Decorates `const` items (that must be owned by a `mod` with the `#[shader_module]` attribute) to
/// indicate that they are specializable/overridable.
#[derive(Debug)]
pub struct AttrOverride {
    pub span: Span,
}

impl Attr for AttrOverride {
    impl_attr_from_ast_no_args!(AttrOverride, "override");

    fn valid_target(&self, target: &Target) -> bool {
        match target {
            Target::Const => true,
            _ => false,
        }
    }
}

/// Decorates `const` items (that must also be decorated with an `#[override]` attribute) to set an
/// override ID.
///
/// See also [risl::id].
#[derive(Debug)]
pub struct AttrOverrideId {
    pub override_id: u32,
    pub span: Span,
}

impl Attr for AttrOverrideId {
    impl_attr_from_ast_single_int_arg!(AttrOverrideId, override_id, "id");

    fn valid_target(&self, target: &Target) -> bool {
        match target {
            Target::Const => true,
            _ => false,
        }
    }
}

/// Decorates overridable `const` items to indicate that the constant does not have a default value.
#[derive(Debug)]
pub struct AttrOverrideRequired {
    pub span: Span,
}

impl Attr for AttrOverrideRequired {
    impl_attr_from_ast_no_args!(AttrOverrideRequired, "override_required");

    fn valid_target(&self, target: &Target) -> bool {
        match target {
            Target::Const => true,
            _ => false,
        }
    }
}

/// Decorates `fn` items (that must be owned by a `mod` with the `#[shader_module]` attribute) to
/// indicate that the function may be used as a "compute" shader entry-point.
///
/// See also [risl::compute].
#[derive(Debug)]
pub struct AttrCompute {
    pub span: Span,
}

impl_entry_point_attr!(AttrCompute, "compute");

/// Decorates compute entry-point functions to set the x, y and z dimensions of the workgroup
/// thread grid.
///
/// See also [risl::shader::workgroup_size].
#[derive(Debug)]
pub struct AttrWorkgroupSize {
    pub workgroup_size: (u32, u32, u32),
    pub span: Span,
}

impl Attr for AttrWorkgroupSize {
    fn try_from_ast(tcx: TyCtxt<'_>, attr: &AttrItem) -> Result<Option<Self>, ErrorGuaranteed> {
        if attr_matches_name(attr, "workgroup_size") {
            if let Some(meta_item_list) = meta_item_list(attr)
                && meta_item_list.len() == 3
            {
                let x = expect_u32(tcx, &meta_item_list[0])?;
                let y = expect_u32(tcx, &meta_item_list[1])?;
                let z = expect_u32(tcx, &meta_item_list[2])?;

                for (value, item) in [x, y, z].into_iter().zip(&meta_item_list) {
                    if value == 0 {
                        return Err(tcx.dcx().span_err(
                            item.span(),
                            "the `workgroup_size` dimensions must be greater than zero",
                        ));
                    }
                }

                return Ok(Some(AttrWorkgroupSize {
                    workgroup_size: (x, y, z),
                    span: attr.span,
                }));
            }

            return Err(tcx.dcx().span_err(
                attr.span,
                "the `workgroup_size` attribute expects three arguments",
            ));
        }

        Ok(None)
    }

    fn valid_target(&self, target: &Target) -> bool {
        match target {
            Target::Fn => true,
            _ => false,
        }
    }

    fn report_invalid_target(&self, tcx: TyCtxt<'_>, span: Span) {
        let mut diagnostic = tcx.dcx().struct_span_err(
            span,
            "the `workgroup_size` attribute can only be applied to free functions",
        );
        diagnostic
            .note("the `workgroup_size` attribute cannot be used in `impl` or `trait` blocks");
        diagnostic.emit();
    }
}

/// Decorates `fn` items (that must be owned by a `mod` with the `#[shader_module]` attribute) to
/// indicate that the function may be used as a "vertex" shader entry-point.
///
/// See also [risl::vertex].
#[derive(Debug)]
pub struct AttrVertex {
    pub span: Span,
}

impl_entry_point_attr!(AttrVertex, "vertex");

/// Decorates `fn` items (that must be owned by a `mod` with the `#[shader_module]` attribute) to
/// indicate that the function may be used as a "fragment" shader entry-point.
///
/// See also [risl::fragment].
#[derive(Debug)]
pub struct AttrFragment {
    pub span: Span,
}

impl_entry_point_attr!(AttrFragment, "fragment");

/// Decorates function parameters or struct fields (for `fn` or `struct` items that must be owned by
/// a `mod` with the `#[shader_module]` attribute) to specify a shader IO binding location.
///
/// See also [risl::location]
#[derive(Debug)]
pub struct AttrLocation {
    pub location: u32,
    pub span: Span,
}

impl Attr for AttrLocation {
    impl_attr_from_ast_single_int_arg!(AttrLocation, location, "location");

    fn valid_target(&self, target: &Target) -> bool {
        match target {
            Target::Param | Target::Field => true,
            _ => false,
        }
    }
}

/// Enumerates the available "builtin" shader IO bindings.
///
/// See also [AttrBuiltin] and [risl::builtin].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum BuiltinName {
    VertexIndex,
    InstanceIndex,
    Position,
    FrontFacing,
    FragDepth,
    SampleIndex,
    SampleMask,
    LocalInvocationId,
    LocalInvocationIndex,
    GlobalInvocationId,
    GlobalInvocationIndex,
    WorkgroupId,
    NumWorkgroups,
}

fn expect_builtin_name(
    tcx: TyCtxt<'_>,
    item: &ast::MetaItemInner,
) -> Result<BuiltinName, ErrorGuaranteed> {
    let builtin_name = item.ident().and_then(|ident| match ident.as_str() {
        "vertex_index" => Some(BuiltinName::VertexIndex),
        "instance_index" => Some(BuiltinName::InstanceIndex),
        "position" => Some(BuiltinName::Position),
        "front_facing" => Some(BuiltinName::FrontFacing),
        "frag_depth" => Some(BuiltinName::FragDepth),
        "sample_index" => Some(BuiltinName::SampleIndex),
        "sample_mask" => Some(BuiltinName::SampleMask),
        "local_invocation_id" => Some(BuiltinName::LocalInvocationId),
        "local_invocation_index" => Some(BuiltinName::LocalInvocationIndex),
        "global_invocation_id" => Some(BuiltinName::GlobalInvocationId),
        "global_invocation_index" => Some(BuiltinName::GlobalInvocationIndex),
        "workgroup_id" => Some(BuiltinName::WorkgroupId),
        "num_workgroups" => Some(BuiltinName::NumWorkgroups),
        _ => None,
    });

    builtin_name.ok_or_else(|| {
        tcx.dcx().span_err(
            item.span(),
            "expected an identifier for a builtin name token",
        )
    })
}

/// Decorates function parameters or struct fields (for `fn` or `struct` items that must be owned by
/// a `mod` with the `#[shader_module]` attribute) to specify a shader "builtin" IO binding.
///
/// See also [risl::builtin]
#[derive(Debug)]
pub struct AttrBuiltin {
    pub builtin_name: BuiltinName,
    pub span: Span,
}

impl AttrBuiltin {
    pub fn is_position(&self) -> bool {
        matches!(self.builtin_name, BuiltinName::Position)
    }
}

impl Attr for AttrBuiltin {
    fn try_from_ast(tcx: TyCtxt<'_>, attr: &AttrItem) -> Result<Option<Self>, ErrorGuaranteed> {
        if attr_matches_name(attr, "builtin") {
            if let Some(meta_item_list) = meta_item_list(attr)
                && meta_item_list.len() == 1
            {
                let builtin_name = expect_builtin_name(tcx, &meta_item_list[0])?;

                return Ok(Some(AttrBuiltin {
                    builtin_name,
                    span: attr.span,
                }));
            }

            return Err(tcx
                .sess
                .dcx()
                .span_err(attr.span, "the `builtin` attribute expects one argument"));
        }

        Ok(None)
    }

    fn valid_target(&self, target: &Target) -> bool {
        match target {
            Target::Param | Target::Field => true,
            _ => false,
        }
    }
}

/// Decorates function parameters or struct fields (that must also be decorated with a
/// `#[builtin(position)]` attribute) to specify that the computation of the result is invariant
/// across different programs and different invocations of the same entry point.
///
/// See also [risl::invariant]
#[derive(Debug)]
pub struct AttrInvariant {
    pub span: Span,
}

impl Attr for AttrInvariant {
    impl_attr_from_ast_no_args!(AttrInvariant, "invariant");

    fn valid_target(&self, target: &Target) -> bool {
        match target {
            Target::Param | Target::Field => true,
            _ => false,
        }
    }
}

/// Enumerates the available interpolation types for the `#[interpolate(...)]` attribute.
///
/// See also [AttrInterpolate] and [risl::interpolate].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum InterpolationTypeName {
    Perspective,
    Linear,
    Flat,
}

fn expect_interpolation_type_name(
    tcx: TyCtxt<'_>,
    item: &ast::MetaItemInner,
) -> Result<InterpolationTypeName, ErrorGuaranteed> {
    let type_name = item.ident().and_then(|ident| match ident.as_str() {
        "perspective" => Some(InterpolationTypeName::Perspective),
        "linear" => Some(InterpolationTypeName::Linear),
        "flat" => Some(InterpolationTypeName::Flat),
        _ => None,
    });

    type_name.ok_or_else(|| {
        tcx.dcx().span_err(
            item.span(),
            "expected an identifier for an interpolation type name token",
        )
    })
}

/// Enumerates the available interpolation sampling methods for the `#[interpolate(...)]` attribute.
///
/// See also [AttrInterpolate] and [risl::interpolate].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum InterpolationSamplingName {
    Center,
    Centroid,
    Sample,
    First,
    Either,
}

fn expect_interpolation_sampling_name(
    tcx: TyCtxt<'_>,
    item: &ast::MetaItemInner,
) -> Result<InterpolationSamplingName, ErrorGuaranteed> {
    let sampling_name = item.ident().and_then(|ident| match ident.as_str() {
        "center" => Some(InterpolationSamplingName::Center),
        "centroid" => Some(InterpolationSamplingName::Centroid),
        "sample" => Some(InterpolationSamplingName::Sample),
        "first" => Some(InterpolationSamplingName::First),
        "either" => Some(InterpolationSamplingName::Either),
        _ => None,
    });

    sampling_name.ok_or_else(|| {
        tcx.dcx().span_err(
            item.span(),
            "expected an identifier for an interpolation sampling name token",
        )
    })
}

/// Decorates function parameters or struct fields (that must also be decorated with a
/// `#[builtin(position)]` attribute) to specify that the computation of the result is invariant
/// across different programs and different invocations of the same entry point.
///
/// See also [risl::invariant]
#[derive(Debug)]
pub struct AttrInterpolate {
    pub type_name: InterpolationTypeName,
    pub sampling_name: Option<InterpolationSamplingName>,
    pub span: Span,
}

impl Attr for AttrInterpolate {
    fn try_from_ast(tcx: TyCtxt<'_>, attr: &AttrItem) -> Result<Option<Self>, ErrorGuaranteed> {
        use InterpolationSamplingName::{Center, Centroid, Either, First, Sample};
        use InterpolationTypeName::{Flat, Linear, Perspective};

        if attr_matches_name(attr, "interpolate") {
            if let Some(meta_item_list) = meta_item_list(attr)
                && (1..=2).contains(&meta_item_list.len())
            {
                let type_name = expect_interpolation_type_name(tcx, &meta_item_list[0])?;
                let sampling_name = meta_item_list
                    .get(1)
                    .map(|item| expect_interpolation_sampling_name(tcx, item))
                    .transpose()?;

                let error = match (type_name, sampling_name) {
                    (Perspective, Some(First | Either)) => Some(
                        "the `perspective` interpolation type requires sampling mode `center`, \
                        `centroid`, or `sample`",
                    ),
                    (Linear, Some(First | Either)) => Some(
                        "the `linear` interpolation type requires sampling mode `center`, \
                        `centroid`, or `sample`",
                    ),
                    (Flat, Some(Center | Centroid | Sample)) => Some(
                        "the `flat` interpolation type requires sampling mode `first` or `either`",
                    ),
                    _ => None,
                };

                if let Some(error) = error {
                    return Err(tcx.dcx().span_err(attr.span, error));
                }

                return Ok(Option::from(AttrInterpolate {
                    type_name,
                    sampling_name,
                    span: attr.span,
                }));
            }

            return Err(tcx.dcx().span_err(
                attr.span,
                "the `interpolate` attribute expects at least one and at most two arguments",
            ));
        }

        Ok(None)
    }

    fn valid_target(&self, target: &Target) -> bool {
        match target {
            Target::Param | Target::Field => true,
            _ => false,
        }
    }
}

/// Decorates struct fields to specify a shader IO binding location.
///
/// See also [risl::location]
#[derive(Debug)]
pub struct AttrBlendSrc {
    pub blend_src: u32,
    pub span: Span,
}

impl Attr for AttrBlendSrc {
    impl_attr_from_ast_single_int_arg!(AttrBlendSrc, blend_src, "blend_src");

    fn valid_target(&self, target: &Target) -> bool {
        match target {
            Target::Field => true,
            _ => false,
        }
    }

    fn report_invalid_target(&self, tcx: TyCtxt<'_>, span: Span) {
        tcx.dcx().span_err(
            span,
            "the `blend_src` attribute is only valid on struct fields",
        );
    }
}

macro_rules! register_attributes {
    ($($field:ident => $Ty:ident,)*) => {
        #[derive(Debug)]
        pub struct Attributes {
            $(pub $field: Option<$Ty>,)*
        }

        impl Attributes {
            fn new() -> Self {
                Self {
                    $($field: None,)*
                }
            }

            fn try_insert(&mut self, tcx: TyCtxt<'_>, attr: &AttrItem) {
                $(
                    if let Ok(Some(attr)) = $Ty::try_from_ast(tcx, attr) {
                        if self.$field.is_some() {
                            let name = match stringify!($field) {
                                "override_" => "override",
                                "override_id" => "id",
                                name => name,
                            };

                            tcx.dcx().span_err(
                                attr.span,
                                format!("duplicate `{name}` attribute definition"),
                            );
                        }

                        self.$field = Some(attr);
                    }
                )*
            }

            pub fn check_target(&self, tcx: TyCtxt<'_>, target: &Target) {
                $(
                    if let Some(attr) = &self.$field {
                        if !attr.valid_target(target) {
                            attr.report_invalid_target(tcx, attr.span);
                        }
                    }
                )*
            }
        }
    }
}

register_attributes!(
    shader_wgsl => AttrShaderWgsl,
    shader_module_interface => AttrShaderModuleInterface,
    shader_module => AttrShaderModule,
    gpu => AttrGpu,
    core_shim => AttrCoreShim,
    resource => AttrResource,
    workgroup_shared => AttrWorkgroupShared,
    override_ => AttrOverride,
    override_id => AttrOverrideId,
    override_required => AttrOverrideRequired,
    compute => AttrCompute,
    workgroup_size => AttrWorkgroupSize,
    vertex => AttrVertex,
    fragment => AttrFragment,
    location => AttrLocation,
    builtin => AttrBuiltin,
    invariant => AttrInvariant,
    interpolate => AttrInterpolate,
    blend_src => AttrBlendSrc,
);

pub fn collect_risl_attributes(tcx: TyCtxt<'_>, attributes: &[Attribute]) -> Attributes {
    let mut result = Attributes::new();

    for attr in attributes {
        if let Attribute::Tool { item, .. } = attr
            && is_risl_attribute(item)
        {
            result.try_insert(tcx, item);
        }
    }

    result
}
