use rustc_public::CrateDef;
use rustc_public::abi::{PassMode, ValueRepr};
use rustc_public::crate_def::Attribute;
use rustc_public::mir::mono::{Instance, MonoItem};
use rustc_public::ty::{RigidTy, TyKind};
use rustc_span::bug;
use slir::BinaryOperator;
use slir::cfg::{BlockPosition, InlineConst, LocalBinding, Terminator};
use slir::ty::{TY_I32, TY_U32};

use crate::slir_build::array_iter;
use crate::slir_build::builder::Builder;
use crate::slir_build::context::CodegenContext;
use crate::stable_cg::traits::{BuilderMethods, MiscCodegenMethods};
use crate::stable_cg::{PlaceRef, TyAndLayout};

pub fn maybe_rislc_intrinsic(item: MonoItem, cx: &CodegenContext) -> Option<MonoItem> {
    let MonoItem::Fn(instance) = item else {
        return Some(item);
    };

    if let Some(intrinsic) = RislIntrinsic::try_from(&instance) {
        match intrinsic {
            RislIntrinsic::Add => define_add(instance, cx),
            RislIntrinsic::Sub => define_sub(instance, cx),
            RislIntrinsic::Mul => define_mul(instance, cx),
            RislIntrinsic::Div => define_div(instance, cx),
            RislIntrinsic::SliceLen => define_slice_len(instance, cx),
            RislIntrinsic::SliceElementRef => define_slice_element_ref(instance, cx),
            RislIntrinsic::SliceRange => define_slice_range(instance, cx),
            RislIntrinsic::SliceIterNew => define_slice_iter_new(instance, cx),
            RislIntrinsic::SliceIterGetUnchecked => define_slice_iter_get_unchecked(instance, cx),
            RislIntrinsic::SliceIterStart => define_slice_iter_start(instance, cx),
            RislIntrinsic::SliceIterSetStart => define_slice_iter_set_start(instance, cx),
            RislIntrinsic::SliceIterEnd => define_slice_iter_end(instance, cx),
            RislIntrinsic::SliceIterSetEnd => define_slice_iter_set_end(instance, cx),
            RislIntrinsic::SliceIterClone => define_slice_iter_clone(instance, cx),
            RislIntrinsic::ArrayIterNew
            | RislIntrinsic::ArrayIterEmpty
            | RislIntrinsic::ArrayIterStartRef
            | RislIntrinsic::ArrayIterEndRef
            | RislIntrinsic::ArrayIterTake
            | RislIntrinsic::ArrayIterPut
            | RislIntrinsic::ArrayIterGetRef
            | RislIntrinsic::ArrayIterSlice => array_iter::define(instance, cx, intrinsic),
            RislIntrinsic::ChainARef
            | RislIntrinsic::CycleOrigRef
            | RislIntrinsic::EnumerateIterRef
            | RislIntrinsic::SkipIterRef
            | RislIntrinsic::TakeIterRef
            | RislIntrinsic::ZipARef => define_iterator_field_ref(instance, cx, 0),
            RislIntrinsic::ChainBRef
            | RislIntrinsic::CycleIterRef
            | RislIntrinsic::EnumerateCountRef
            | RislIntrinsic::PeekablePeekedRef
            | RislIntrinsic::SkipNRef
            | RislIntrinsic::TakeNRef
            | RislIntrinsic::ZipBRef => define_iterator_field_ref(instance, cx, 1),
            RislIntrinsic::ZipIndexRef => define_iterator_field_ref(instance, cx, 2),
            RislIntrinsic::ZipLenRef => define_iterator_field_ref(instance, cx, 3),
            RislIntrinsic::MemResourceAsRef => define_mem_resource_as_ref(instance, cx),
            RislIntrinsic::OptionUnwrapUnchecked => define_option_unwrap_unchecked(instance, cx),
            RislIntrinsic::NonZeroNew => define_non_zero_new(instance, cx),
            RislIntrinsic::NonZeroNewUnchecked => define_non_zero_new_unchecked(instance, cx),
            RislIntrinsic::NonZeroGet => define_non_zero_get(instance, cx),
            RislIntrinsic::MinF32 => define_min_op(instance, cx),
            RislIntrinsic::MaxF32 => define_max_op(instance, cx),
            RislIntrinsic::RoundTiesEvenF32 => define_round_ties_even_op(instance, cx),
            RislIntrinsic::SaturateF32 => define_saturate_op(instance, cx),
            RislIntrinsic::FloorF32 => define_floor_op(instance, cx),
            RislIntrinsic::CeilF32 => define_ceil_op(instance, cx),
            RislIntrinsic::ClampF32
            | RislIntrinsic::ClampU32
            | RislIntrinsic::ClampI32
            | RislIntrinsic::ClampUsize
            | RislIntrinsic::ClampIsize => define_clamp_op(instance, cx),
            RislIntrinsic::FractF32 => define_fract_op(instance, cx),
            RislIntrinsic::MulAddF32 => define_mul_add_op(instance, cx),
            RislIntrinsic::TruncF32 => define_trunc_op(instance, cx),
            RislIntrinsic::SqrtF32 => define_sqrt_op(instance, cx),
            RislIntrinsic::InverseSqrtF32 => define_inverse_sqrt_op(instance, cx),
            RislIntrinsic::ExpF32 => define_exp_op(instance, cx),
            RislIntrinsic::Exp2F32 => define_exp2_op(instance, cx),
            RislIntrinsic::LnF32 => define_ln_op(instance, cx),
            RislIntrinsic::Log2F32 => define_log2_op(instance, cx),
            RislIntrinsic::PowfF32 => define_powf_op(instance, cx),
            RislIntrinsic::StepF32 => define_step_op(instance, cx),
            RislIntrinsic::SmoothStepF32 => define_smoothstep_op(instance, cx),
            RislIntrinsic::CosF32 => define_cos_op(instance, cx),
            RislIntrinsic::AcosF32 => define_acos_op(instance, cx),
            RislIntrinsic::CoshF32 => define_cosh_op(instance, cx),
            RislIntrinsic::AcoshF32 => define_acosh_op(instance, cx),
            RislIntrinsic::SinF32 => define_sin_op(instance, cx),
            RislIntrinsic::AsinF32 => define_asin_op(instance, cx),
            RislIntrinsic::SinhF32 => define_sinh_op(instance, cx),
            RislIntrinsic::AsinhF32 => define_asinh_op(instance, cx),
            RislIntrinsic::TanF32 => define_tan_op(instance, cx),
            RislIntrinsic::AtanF32 => define_atan_op(instance, cx),
            RislIntrinsic::TanhF32 => define_tanh_op(instance, cx),
            RislIntrinsic::AtanhF32 => define_atanh_op(instance, cx),
            RislIntrinsic::ToRadiansF32 => define_to_radians_op(instance, cx),
            RislIntrinsic::ToDegreesF32 => define_to_degrees_op(instance, cx),
        }

        None
    } else {
        Some(MonoItem::Fn(instance))
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum RislIntrinsic {
    Add,
    Sub,
    Mul,
    Div,
    SliceLen,
    SliceElementRef,
    SliceRange,
    SliceIterNew,
    SliceIterGetUnchecked,
    SliceIterStart,
    SliceIterSetStart,
    SliceIterEnd,
    SliceIterSetEnd,
    SliceIterClone,
    ArrayIterNew,
    ArrayIterEmpty,
    ArrayIterStartRef,
    ArrayIterEndRef,
    ArrayIterTake,
    ArrayIterPut,
    ArrayIterGetRef,
    ArrayIterSlice,
    ChainARef,
    ChainBRef,
    CycleOrigRef,
    CycleIterRef,
    EnumerateIterRef,
    EnumerateCountRef,
    PeekablePeekedRef,
    SkipIterRef,
    SkipNRef,
    TakeIterRef,
    TakeNRef,
    ZipARef,
    ZipBRef,
    ZipIndexRef,
    ZipLenRef,
    MemResourceAsRef,
    OptionUnwrapUnchecked,
    NonZeroNew,
    NonZeroNewUnchecked,
    NonZeroGet,
    MinF32,
    MaxF32,
    RoundTiesEvenF32,
    SaturateF32,
    FloorF32,
    CeilF32,
    ClampF32,
    ClampU32,
    ClampI32,
    ClampUsize,
    ClampIsize,
    FractF32,
    MulAddF32,
    TruncF32,
    SqrtF32,
    InverseSqrtF32,
    ExpF32,
    Exp2F32,
    LnF32,
    Log2F32,
    PowfF32,
    StepF32,
    SmoothStepF32,
    CosF32,
    AcosF32,
    CoshF32,
    AcoshF32,
    SinF32,
    AsinF32,
    SinhF32,
    AsinhF32,
    TanF32,
    AtanF32,
    TanhF32,
    AtanhF32,
    ToRadiansF32,
    ToDegreesF32,
}

impl RislIntrinsic {
    pub fn try_from(instance: &Instance) -> Option<Self> {
        instance
            .def
            .tool_attrs(&["rislc".into(), "intrinsic".into()])
            .first()
            .map(resolve_intrinsic)
    }
}

fn resolve_intrinsic(attr: &Attribute) -> RislIntrinsic {
    match attr.as_str().trim() {
        "#[rislc::intrinsic(add)]" => RislIntrinsic::Add,
        "#[rislc::intrinsic(sub)]" => RislIntrinsic::Sub,
        "#[rislc::intrinsic(mul)]" => RislIntrinsic::Mul,
        "#[rislc::intrinsic(div)]" => RislIntrinsic::Div,
        "#[rislc::intrinsic(slice_len)]" => RislIntrinsic::SliceLen,
        "#[rislc::intrinsic(slice_element_ref)]" => RislIntrinsic::SliceElementRef,
        "#[rislc::intrinsic(slice_range)]" => RislIntrinsic::SliceRange,
        "#[rislc::intrinsic(slice_iter_new)]" => RislIntrinsic::SliceIterNew,
        "#[rislc::intrinsic(slice_iter_get_unchecked)]" => RislIntrinsic::SliceIterGetUnchecked,
        "#[rislc::intrinsic(slice_iter_start)]" => RislIntrinsic::SliceIterStart,
        "#[rislc::intrinsic(slice_iter_set_start)]" => RislIntrinsic::SliceIterSetStart,
        "#[rislc::intrinsic(slice_iter_end)]" => RislIntrinsic::SliceIterEnd,
        "#[rislc::intrinsic(slice_iter_set_end)]" => RislIntrinsic::SliceIterSetEnd,
        "#[rislc::intrinsic(slice_iter_clone)]" => RislIntrinsic::SliceIterClone,
        "#[rislc::intrinsic(array_iter_new)]" => RislIntrinsic::ArrayIterNew,
        "#[rislc::intrinsic(array_iter_empty)]" => RislIntrinsic::ArrayIterEmpty,
        "#[rislc::intrinsic(array_iter_start_ref)]" => RislIntrinsic::ArrayIterStartRef,
        "#[rislc::intrinsic(array_iter_end_ref)]" => RislIntrinsic::ArrayIterEndRef,
        "#[rislc::intrinsic(array_iter_take)]" => RislIntrinsic::ArrayIterTake,
        "#[rislc::intrinsic(array_iter_put)]" => RislIntrinsic::ArrayIterPut,
        "#[rislc::intrinsic(array_iter_get_ref)]" => RislIntrinsic::ArrayIterGetRef,
        "#[rislc::intrinsic(array_iter_slice)]" => RislIntrinsic::ArrayIterSlice,
        "#[rislc::intrinsic(chain_a_ref)]" => RislIntrinsic::ChainARef,
        "#[rislc::intrinsic(chain_b_ref)]" => RislIntrinsic::ChainBRef,
        "#[rislc::intrinsic(cycle_orig_ref)]" => RislIntrinsic::CycleOrigRef,
        "#[rislc::intrinsic(cycle_iter_ref)]" => RislIntrinsic::CycleIterRef,
        "#[rislc::intrinsic(enumerate_iter_ref)]" => RislIntrinsic::EnumerateIterRef,
        "#[rislc::intrinsic(enumerate_count_ref)]" => RislIntrinsic::EnumerateCountRef,
        "#[rislc::intrinsic(peekable_peeked_ref)]" => RislIntrinsic::PeekablePeekedRef,
        "#[rislc::intrinsic(skip_iter_ref)]" => RislIntrinsic::SkipIterRef,
        "#[rislc::intrinsic(skip_n_ref)]" => RislIntrinsic::SkipNRef,
        "#[rislc::intrinsic(take_iter_ref)]" => RislIntrinsic::TakeIterRef,
        "#[rislc::intrinsic(take_n_ref)]" => RislIntrinsic::TakeNRef,
        "#[rislc::intrinsic(zip_a_ref)]" => RislIntrinsic::ZipARef,
        "#[rislc::intrinsic(zip_b_ref)]" => RislIntrinsic::ZipBRef,
        "#[rislc::intrinsic(zip_index_ref)]" => RislIntrinsic::ZipIndexRef,
        "#[rislc::intrinsic(zip_len_ref)]" => RislIntrinsic::ZipLenRef,
        "#[rislc::intrinsic(mem_resource_as_ref)]" => RislIntrinsic::MemResourceAsRef,
        "#[rislc::intrinsic(option_unwrap_unchecked)]" => RislIntrinsic::OptionUnwrapUnchecked,
        "#[rislc::intrinsic(non_zero_new)]" => RislIntrinsic::NonZeroNew,
        "#[rislc::intrinsic(non_zero_new_unchecked)]" => RislIntrinsic::NonZeroNewUnchecked,
        "#[rislc::intrinsic(non_zero_get)]" => RislIntrinsic::NonZeroGet,
        "#[rislc::intrinsic(min_f32)]" => RislIntrinsic::MinF32,
        "#[rislc::intrinsic(max_f32)]" => RislIntrinsic::MaxF32,
        "#[rislc::intrinsic(round_ties_even_f32)]" => RislIntrinsic::RoundTiesEvenF32,
        "#[rislc::intrinsic(saturate_f32)]" => RislIntrinsic::SaturateF32,
        "#[rislc::intrinsic(floor_f32)]" => RislIntrinsic::FloorF32,
        "#[rislc::intrinsic(ceil_f32)]" => RislIntrinsic::CeilF32,
        "#[rislc::intrinsic(clamp_f32)]" => RislIntrinsic::ClampF32,
        "#[rislc::intrinsic(clamp_u32)]" => RislIntrinsic::ClampU32,
        "#[rislc::intrinsic(clamp_i32)]" => RislIntrinsic::ClampI32,
        "#[rislc::intrinsic(clamp_usize)]" => RislIntrinsic::ClampUsize,
        "#[rislc::intrinsic(clamp_isize)]" => RislIntrinsic::ClampIsize,
        "#[rislc::intrinsic(fract_f32)]" => RislIntrinsic::FractF32,
        "#[rislc::intrinsic(mul_add_f32)]" => RislIntrinsic::MulAddF32,
        "#[rislc::intrinsic(trunc_f32)]" => RislIntrinsic::TruncF32,
        "#[rislc::intrinsic(sqrt_f32)]" => RislIntrinsic::SqrtF32,
        "#[rislc::intrinsic(inverse_sqrt_f32)]" => RislIntrinsic::InverseSqrtF32,
        "#[rislc::intrinsic(exp_f32)]" => RislIntrinsic::ExpF32,
        "#[rislc::intrinsic(exp2_f32)]" => RislIntrinsic::Exp2F32,
        "#[rislc::intrinsic(ln_f32)]" => RislIntrinsic::LnF32,
        "#[rislc::intrinsic(log2_f32)]" => RislIntrinsic::Log2F32,
        "#[rislc::intrinsic(powf_f32)]" => RislIntrinsic::PowfF32,
        "#[rislc::intrinsic(step_f32)]" => RislIntrinsic::StepF32,
        "#[rislc::intrinsic(smoothstep_f32)]" => RislIntrinsic::SmoothStepF32,
        "#[rislc::intrinsic(cos_f32)]" => RislIntrinsic::CosF32,
        "#[rislc::intrinsic(acos_f32)]" => RislIntrinsic::AcosF32,
        "#[rislc::intrinsic(cosh_f32)]" => RislIntrinsic::CoshF32,
        "#[rislc::intrinsic(acosh_f32)]" => RislIntrinsic::AcoshF32,
        "#[rislc::intrinsic(sin_f32)]" => RislIntrinsic::SinF32,
        "#[rislc::intrinsic(asin_f32)]" => RislIntrinsic::AsinF32,
        "#[rislc::intrinsic(sinh_f32)]" => RislIntrinsic::SinhF32,
        "#[rislc::intrinsic(asinh_f32)]" => RislIntrinsic::AsinhF32,
        "#[rislc::intrinsic(tan_f32)]" => RislIntrinsic::TanF32,
        "#[rislc::intrinsic(atan_f32)]" => RislIntrinsic::AtanF32,
        "#[rislc::intrinsic(tanh_f32)]" => RislIntrinsic::TanhF32,
        "#[rislc::intrinsic(atanh_f32)]" => RislIntrinsic::AtanhF32,
        "#[rislc::intrinsic(to_radians_f32)]" => RislIntrinsic::ToRadiansF32,
        "#[rislc::intrinsic(to_degrees_f32)]" => RislIntrinsic::ToDegreesF32,
        _ => bug!("unsupported rislc intrinsic: {}", attr.as_str()),
    }
}

fn define_arith_op(instance: Instance, cx: &CodegenContext, op: BinaryOperator) {
    let function = cx.get_fn(&instance);
    let fn_abi = instance
        .fn_abi()
        .expect("should have a known ABI during codegen");

    let lhs_mode = &fn_abi.args[0].mode;
    let rhs_mode = &fn_abi.args[1].mode;
    let ret_mode = &fn_abi.ret.mode;

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let (lhs_arg, rhs_arg, ret_binding) = match ret_mode {
        PassMode::Direct(_) => (body.argument_values()[0], body.argument_values()[1], None),
        PassMode::Indirect { .. } => (
            body.argument_values()[1],
            body.argument_values()[2],
            Some(body.argument_values()[0]),
        ),
        _ => bug!("unexpected return value pass-mode: {:?}", ret_mode),
    };

    let mut resolve_operand = |arg: LocalBinding, mode: &PassMode| match mode {
        PassMode::Direct(_) => arg,
        PassMode::Indirect { .. } => {
            let (_, operand) = cfg.add_stmt_op_load(bb, BlockPosition::Append, arg.into());

            operand
        }
        _ => bug!("unexpected argument pass-mode: {:?}", mode),
    };

    let lhs = resolve_operand(lhs_arg, lhs_mode);
    let rhs = resolve_operand(rhs_arg, rhs_mode);

    let (_, result) = cfg.add_stmt_op_binary(bb, BlockPosition::Append, op, lhs.into(), rhs.into());

    if let Some(ret_binding) = ret_binding {
        cfg.add_stmt_op_store(bb, BlockPosition::Append, ret_binding.into(), result.into());
    } else {
        cfg.set_terminator(bb, Terminator::return_value(result.into()));
    }
}

fn define_add(instance: Instance, cx: &CodegenContext) {
    define_arith_op(instance, cx, BinaryOperator::Add);
}

fn define_sub(instance: Instance, cx: &CodegenContext) {
    define_arith_op(instance, cx, BinaryOperator::Sub);
}

fn define_mul(instance: Instance, cx: &CodegenContext) {
    define_arith_op(instance, cx, BinaryOperator::Mul);
}

fn define_div(instance: Instance, cx: &CodegenContext) {
    define_arith_op(instance, cx, BinaryOperator::Div);
}

fn define_min_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let lhs = body.argument_values()[0];
    let rhs = body.argument_values()[1];

    let (_, result) = cfg.add_stmt_op_min(bb, BlockPosition::Append, lhs.into(), rhs.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_max_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let lhs = body.argument_values()[0];
    let rhs = body.argument_values()[1];

    let (_, result) = cfg.add_stmt_op_max(bb, BlockPosition::Append, lhs.into(), rhs.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_round_ties_even_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_round_to_even(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_floor_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_floor(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_ceil_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_ceil(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_saturate_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_saturate(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_clamp_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];
    let min = body.argument_values()[1];
    let max = body.argument_values()[2];

    let (_, result) = cfg.add_stmt_op_clamp(
        bb,
        BlockPosition::Append,
        value.into(),
        min.into(),
        max.into(),
    );

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_fract_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_fract(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_mul_add_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let a = body.argument_values()[0];
    let b = body.argument_values()[1];
    let c = body.argument_values()[2];

    let (_, result) =
        cfg.add_stmt_op_fused_mul_add(bb, BlockPosition::Append, a.into(), b.into(), c.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_trunc_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_trunc(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_sqrt_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_sqrt(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_inverse_sqrt_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_inverse_sqrt(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_exp_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_exp(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_exp2_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_exp2(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_ln_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_log(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_log2_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_log2(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_powf_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let base = body.argument_values()[0];
    let exp = body.argument_values()[1];

    let (_, result) = cfg.add_stmt_op_powf(bb, BlockPosition::Append, base.into(), exp.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_step_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let edge = body.argument_values()[0];
    let x = body.argument_values()[1];

    let (_, result) = cfg.add_stmt_op_step(bb, BlockPosition::Append, edge.into(), x.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_smoothstep_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let edge0 = body.argument_values()[0];
    let edge1 = body.argument_values()[1];
    let x = body.argument_values()[2];

    let (_, result) = cfg.add_stmt_op_smoothstep(
        bb,
        BlockPosition::Append,
        edge0.into(),
        edge1.into(),
        x.into(),
    );

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_cos_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_cos(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_acos_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_acos(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_cosh_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_cosh(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_acosh_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_acosh(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_sin_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_sin(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_asin_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_asin(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_sinh_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_sinh(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_asinh_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_asinh(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_tan_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_tan(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_atan_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_atan(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_tanh_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_tanh(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_atanh_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_atanh(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_to_radians_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_to_radians(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_to_degrees_op(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    let value = body.argument_values()[0];

    let (_, result) = cfg.add_stmt_op_to_degrees(bb, BlockPosition::Append, value.into());

    cfg.set_terminator(bb, Terminator::return_value(result.into()));
}

fn define_slice_len(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let slice_len = body.argument_values()[1];
    let bb = body.entry_block();

    cfg.set_terminator(bb, Terminator::return_value(slice_len.into()));
}

fn define_slice_element_ref(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");

    let slice_ptr = body.argument_values()[0];
    // Note: rustc generates 2 arguments to represent the "fat" slice pointer; first the actual
    // pointer, and then the length. We don't make use of the length argument here, so we skip over
    // it.
    let index = body.argument_values()[2];

    let bb = body.entry_block();

    let (_, elem_ptr) =
        cfg.add_stmt_op_element_ptr(bb, BlockPosition::Append, slice_ptr.into(), index.into());

    cfg.set_terminator(bb, Terminator::return_value(elem_ptr.into()));
}

fn define_slice_range(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);
    let ret_ty = cx.module.borrow().fn_sigs[function]
        .ret_ty
        .expect("should have a return value");

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");

    let in_slice_ptr = body.argument_values()[0];
    let in_slice_len = body.argument_values()[1];
    let start = body.argument_values()[2];
    let end = body.argument_values()[3];

    // Note that this intrinsic assumes that `start <= end` and `end <= in_slice_len`. All uses of
    // this intrinsic in the `risl` crate should observe these invariants.

    let bb = body.entry_block();

    // We represent fat-pointer (ptr, len) pair values as structs in SLIR. We don't currently have a
    // way to create or manipulate a struct value directly in SLIR. Instead we add an alloca
    // statement here, construct the return value in the alloca, then load the value and return it.
    // The memory-to-value-flow transform we apply to the SLIR will eliminate the alloca later.
    let (_, alloca_ptr) = cfg.add_stmt_op_alloca(bb, BlockPosition::Append, ret_ty);

    // Compute the new slice pointer
    let (_, out_slice_ptr) =
        cfg.add_stmt_op_offset_slice(bb, BlockPosition::Append, in_slice_ptr.into(), start.into());
    // Store the new slice pointer
    let (_, out_slice_ptr_ptr) =
        cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, alloca_ptr.into(), 0);
    cfg.add_stmt_op_store(
        bb,
        BlockPosition::Append,
        out_slice_ptr_ptr.into(),
        out_slice_ptr.into(),
    );
    // Compute the new len.
    let (_, out_len) = cfg.add_stmt_op_binary(
        bb,
        BlockPosition::Append,
        BinaryOperator::Sub,
        end.into(),
        start.into(),
    );
    // Store the new len
    let (_, out_len_ptr) =
        cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, alloca_ptr.into(), 1);
    cfg.add_stmt_op_store(
        bb,
        BlockPosition::Append,
        out_len_ptr.into(),
        out_len.into(),
    );
    let (_, ret_value) = cfg.add_stmt_op_load(bb, BlockPosition::Append, alloca_ptr.into());

    cfg.set_terminator(bb, Terminator::return_value(ret_value.into()));
}

fn define_slice_iter_new(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");

    let ret_ptr = body.argument_values()[0];
    let in_slice_ptr = body.argument_values()[1];
    let in_slice_len = body.argument_values()[2];

    let bb = body.entry_block();

    let (_, out_slice_ptr_ptr) =
        cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, ret_ptr.into(), 0);
    cfg.add_stmt_op_store(
        bb,
        BlockPosition::Append,
        out_slice_ptr_ptr.into(),
        in_slice_ptr.into(),
    );
    let (_, out_start_ptr) =
        cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, ret_ptr.into(), 1);
    cfg.add_stmt_op_store(bb, BlockPosition::Append, out_start_ptr.into(), 0u32.into());
    let (_, out_end_ptr) = cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, ret_ptr.into(), 2);
    cfg.add_stmt_op_store(
        bb,
        BlockPosition::Append,
        out_end_ptr.into(),
        in_slice_len.into(),
    );

    cfg.set_terminator(bb, Terminator::return_void())
}

fn define_slice_iter_get_unchecked(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");

    let iter_ptr = body.argument_values()[0];
    let index = body.argument_values()[1];

    let bb = body.entry_block();

    let (_, slice_ptr_ptr) =
        cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, iter_ptr.into(), 0);
    let (_, slice_ptr) = cfg.add_stmt_op_load(bb, BlockPosition::Append, slice_ptr_ptr.into());
    let (_, element_ptr) =
        cfg.add_stmt_op_element_ptr(bb, BlockPosition::Append, slice_ptr.into(), index.into());

    cfg.set_terminator(bb, Terminator::return_value(element_ptr.into()));
}

fn define_slice_iter_start(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");

    let iter_ptr = body.argument_values()[0];

    let bb = body.entry_block();

    let (_, start_ptr) = cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, iter_ptr.into(), 1);
    let (_, start) = cfg.add_stmt_op_load(bb, BlockPosition::Append, start_ptr.into());

    cfg.set_terminator(bb, Terminator::return_value(start.into()));
}

fn define_slice_iter_set_start(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");

    let iter_ptr = body.argument_values()[0];
    let start = body.argument_values()[1];

    let bb = body.entry_block();

    let (_, start_ptr) = cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, iter_ptr.into(), 1);
    cfg.add_stmt_op_store(bb, BlockPosition::Append, start_ptr.into(), start.into());

    cfg.set_terminator(bb, Terminator::return_void());
}

fn define_slice_iter_end(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");

    let iter_ptr = body.argument_values()[0];

    let bb = body.entry_block();

    let (_, end_ptr) = cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, iter_ptr.into(), 2);
    let (_, end) = cfg.add_stmt_op_load(bb, BlockPosition::Append, end_ptr.into());

    cfg.set_terminator(bb, Terminator::return_value(end.into()));
}

fn define_slice_iter_set_end(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");

    let iter_ptr = body.argument_values()[0];
    let end = body.argument_values()[1];

    let bb = body.entry_block();

    let (_, end_ptr) = cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, iter_ptr.into(), 2);
    cfg.add_stmt_op_store(bb, BlockPosition::Append, end_ptr.into(), end.into());

    cfg.set_terminator(bb, Terminator::return_void());
}

fn define_slice_iter_clone(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);
    let fn_abi = instance
        .fn_abi()
        .expect("should have a known ABI during codegen");
    let ret_mode = &fn_abi.ret.mode;

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");

    let bb = body.entry_block();

    let ret_ptr = body.argument_values()[0];
    let iter_ptr = body.argument_values()[1];

    let (_, val) = cfg.add_stmt_op_load(bb, BlockPosition::Append, iter_ptr.into());
    cfg.add_stmt_op_store(bb, BlockPosition::Append, ret_ptr.into(), val.into());

    cfg.set_terminator(bb, Terminator::return_void());
}

fn define_iterator_field_ref(instance: Instance, cx: &CodegenContext, field: u32) {
    let function = cx.get_fn(&instance);
    let fn_abi = instance
        .fn_abi()
        .expect("intrinsic must have known ABI at codegen time");
    let TyKind::RigidTy(RigidTy::Ref(_, iter_ty, _)) = fn_abi.args[0].ty.kind() else {
        bug!("iterator field intrinsic must take a reference");
    };

    let (bb, iter_ptr) = {
        let cfg = cx.cfg.borrow();
        let body = cfg
            .get_function_body(function)
            .expect("function should have been predefined");

        (body.entry_block(), body.argument_values()[0])
    };

    // MIR projection accounts for scalar-pair field reordering and erased fields.
    let mut builder = Builder::build(cx, bb);
    let iter = PlaceRef::new_sized(iter_ptr.into(), TyAndLayout::expect_from_ty(iter_ty));
    let field = iter.project_field(&mut builder, field as usize);

    builder.ret(field.val.llval);
}

fn define_mem_resource_as_ref(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let module = cx.module.borrow();
    let fn_sig = &module.fn_sigs[function];
    let ptr_ty = fn_sig.args[0].ty;
    let ret_ty = fn_sig.ret_ty.expect("should return a reference");

    let fn_abi = instance
        .fn_abi()
        .expect("intrinsic must have known ABI at codegen time");
    let ret_abi = fn_abi.ret.layout.shape().value_repr;

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();
    let ptr_arg = body.argument_values()[0];

    // Note that the pointer argument type will have already been unpacked, see
    // super::context::CodegenContext::try_register_as_rislc_mem_resource_ty.

    if matches!(ret_abi, ValueRepr::ScalarPair { .. }) {
        // The mem resource contains an unsized type. In this case we'll have to return a pair
        // consisting of the pointer and the length of the array or the unsized tail value.
        let (_, alloca_ptr) = cfg.add_stmt_op_alloca(bb, BlockPosition::Append, ret_ty);

        let (_, ptr_ptr) =
            cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, alloca_ptr.into(), 0);
        cfg.add_stmt_op_store(bb, BlockPosition::Append, ptr_ptr.into(), ptr_arg.into());

        let (_, len_ptr) =
            cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, alloca_ptr.into(), 1);
        let (_, len) = cfg.add_stmt_op_array_length(bb, BlockPosition::Append, ptr_arg.into());
        cfg.add_stmt_op_store(bb, BlockPosition::Append, len_ptr.into(), len.into());

        let (_, pair) = cfg.add_stmt_op_load(bb, BlockPosition::Append, alloca_ptr.into());

        cfg.set_terminator(bb, Terminator::return_value(pair.into()));
    } else {
        // The mem resource contains a sized type. In this case we simply return the pointer
        // argument.
        cfg.set_terminator(bb, Terminator::return_value(ptr_arg.into()));
    }
}

fn define_option_unwrap_unchecked(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);
    let fn_abi = instance
        .fn_abi()
        .expect("should have a known ABI during codegen");

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");
    let bb = body.entry_block();

    if matches!(fn_abi.ret.mode, PassMode::Ignore) {
        cfg.set_terminator(bb, Terminator::return_void());

        return;
    }

    // Multi-variant enums are always passed indirectly by RISL's ABI.
    assert!(matches!(fn_abi.args[0].mode, PassMode::Indirect { .. }));

    let indirect_ret = matches!(fn_abi.ret.mode, PassMode::Indirect { .. });
    let option_ptr = body.argument_values()[usize::from(indirect_ret)];
    let ret_ptr = indirect_ret.then(|| body.argument_values()[0]);

    // The caller guarantees `Some` (variant `1`); under that condition this should be safe.
    let (_, some_ptr) =
        cfg.add_stmt_op_variant_ptr(bb, BlockPosition::Append, option_ptr.into(), 1);
    let (_, value_ptr) = cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, some_ptr.into(), 0);
    let (_, value) = cfg.add_stmt_op_load(bb, BlockPosition::Append, value_ptr.into());

    if let Some(ret_ptr) = ret_ptr {
        cfg.add_stmt_op_store(bb, BlockPosition::Append, ret_ptr.into(), value.into());
        cfg.set_terminator(bb, Terminator::return_void());
    } else {
        cfg.set_terminator(bb, Terminator::return_value(value.into()));
    }
}

fn define_non_zero_new(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");

    let ret_ptr = body.argument_values()[0];
    let n = body.argument_values()[1];

    let entry_bb = body.entry_block();
    let zero_bb = cfg.add_basic_block(function);
    let non_zero_bb = cfg.add_basic_block(function);

    let ty = cfg[n].ty();

    let zero_value = match ty {
        TY_U32 => InlineConst::U32(0),
        TY_I32 => InlineConst::I32(0),
        _ => panic!("`u32` and `i32` are the only zeroable types supported by RISL"),
    };
    let (_, is_zero) = cfg.add_stmt_op_binary(
        entry_bb,
        BlockPosition::Append,
        BinaryOperator::Eq,
        n.into(),
        zero_value.into(),
    );

    cfg.set_terminator(
        entry_bb,
        Terminator::branch_bool(is_zero, zero_bb, non_zero_bb),
    );

    // Handle the "zero" case.
    cfg.add_stmt_op_set_discriminant(zero_bb, BlockPosition::Append, ret_ptr.into(), 0);
    cfg.set_terminator(zero_bb, Terminator::return_void());

    // Handle the "non-zero" case.
    let (_, some_ptr) =
        cfg.add_stmt_op_variant_ptr(non_zero_bb, BlockPosition::Append, ret_ptr.into(), 1);
    let (_, val_ptr) =
        cfg.add_stmt_op_field_ptr(non_zero_bb, BlockPosition::Append, some_ptr.into(), 0);
    cfg.add_stmt_op_store(non_zero_bb, BlockPosition::Append, val_ptr.into(), n.into());
    cfg.add_stmt_op_set_discriminant(non_zero_bb, BlockPosition::Append, ret_ptr.into(), 1);
    cfg.set_terminator(non_zero_bb, Terminator::return_void());
}

fn define_non_zero_new_unchecked(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");

    let n = body.argument_values()[0];

    let entry_bb = body.entry_block();
    cfg.set_terminator(entry_bb, Terminator::return_value(n.into()));
}

fn define_non_zero_get(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg
        .get_function_body(function)
        .expect("function should have been predefined");

    let n = body.argument_values()[0];

    let entry_bb = body.entry_block();
    cfg.set_terminator(entry_bb, Terminator::return_value(n.into()));
}
