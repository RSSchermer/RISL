use rustc_public::abi::{FnAbi, PassMode};
use rustc_public::mir::mono::Instance;
use rustc_public::ty::Ty;
use slir::BinaryOperator;
use slir::cfg::{BasicBlock, BlockPosition, Cfg, LocalBinding, Terminator, Value};

use super::context::CodegenContext;
use super::risl_intrinsic::RislIntrinsic;
use crate::stable_cg::TyAndLayout;
use crate::stable_cg::traits::MiscCodegenMethods;

pub fn define(instance: Instance, cx: &CodegenContext, intrinsic: RislIntrinsic) {
    match intrinsic {
        RislIntrinsic::ArrayIterNew => define_array_iter_new(instance, cx),
        RislIntrinsic::ArrayIterEmpty => define_array_iter_empty(instance, cx),
        RislIntrinsic::ArrayIterStartRef => define_array_iter_start_ref(instance, cx),
        RislIntrinsic::ArrayIterEndRef => define_array_iter_end_ref(instance, cx),
        RislIntrinsic::ArrayIterTake => define_array_iter_take(instance, cx),
        RislIntrinsic::ArrayIterPut => define_array_iter_put(instance, cx),
        RislIntrinsic::ArrayIterGetRef => define_array_iter_get_ref(instance, cx),
        RislIntrinsic::ArrayIterSlice => define_array_iter_slice(instance, cx),
        _ => unreachable!(),
    }
}

fn argument(
    cx: &CodegenContext,
    cfg: &mut Cfg,
    bb: BasicBlock,
    abi: &FnAbi,
    args: &[LocalBinding],
    index: usize,
) -> Option<Value> {
    let ret_offset = match abi.ret.mode {
        PassMode::Indirect { .. } => 1,
        PassMode::IndirectUnsized { .. } => {
            unreachable!("unsized returns are not supported by RISL")
        }
        _ => 0,
    };

    let offset = ret_offset
        + abi.args[..index]
            .iter()
            .map(|arg| match arg.mode {
                PassMode::Ignore => 0,
                PassMode::Pair(..) => 2,
                PassMode::IndirectUnsized { .. } => {
                    unreachable!("unsized arguments are not supported by RISL")
                }
                _ => 1,
            })
            .sum::<usize>();

    match abi.args[index].mode {
        PassMode::Ignore => None,
        PassMode::Direct(_) => Some(args[offset].into()),
        PassMode::Indirect { .. } => {
            let (_, result) = cfg.add_stmt_op_load(bb, BlockPosition::Append, args[offset].into());

            Some(result.into())
        }
        PassMode::Pair(..) => {
            let ty = cx.ty_and_layout_resolve(&TyAndLayout::expect_from_ty(abi.args[index].ty));
            let (_, ptr) = cfg.add_stmt_op_alloca(bb, BlockPosition::Append, ty);

            for field in 0..2 {
                let (_, part) =
                    cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, ptr.into(), field);

                cfg.add_stmt_op_store(
                    bb,
                    BlockPosition::Append,
                    part.into(),
                    args[offset + field as usize].into(),
                );
            }

            let (_, result) = cfg.add_stmt_op_load(bb, BlockPosition::Append, ptr.into());

            Some(result.into())
        }
        PassMode::IndirectUnsized { .. } => {
            unreachable!("unsized arguments are not supported by RISL")
        }
        PassMode::Cast { .. } => unreachable!("not supported by RISL"),
    }
}

fn return_value(
    cfg: &mut Cfg,
    bb: BasicBlock,
    abi: &FnAbi,
    args: &[LocalBinding],
    value: Option<Value>,
) {
    let terminator = match abi.ret.mode {
        PassMode::Ignore => Terminator::return_void(),
        PassMode::Indirect { .. } => {
            cfg.add_stmt_op_store(bb, BlockPosition::Append, args[0].into(), value.unwrap());

            Terminator::return_void()
        }
        PassMode::Direct(_) | PassMode::Pair(..) => Terminator::return_value(value.unwrap()),
        PassMode::IndirectUnsized { .. } => {
            unreachable!("unsized returns are not supported by RISL")
        }
        PassMode::Cast { .. } => unreachable!("not supported by RISL"),
    };

    cfg.set_terminator(bb, terminator);
}

fn field_load(cfg: &mut Cfg, bb: BasicBlock, ptr: Value, field: u32) -> Value {
    let (_, ptr) = cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, ptr, field);
    let (_, result) = cfg.add_stmt_op_load(bb, BlockPosition::Append, ptr.into());

    result.into()
}

fn element_layout_and_count(instance: Instance) -> (TyAndLayout, u32) {
    let generics = instance.args();
    let element_ty = *generics.0[0].expect_ty();
    let count = generics.0[1].expect_const().eval_target_usize().unwrap();
    let count = u32::try_from(count).unwrap();

    (TyAndLayout::expect_from_ty(element_ty), count)
}

fn element_ptr(
    instance: Instance,
    cx: &CodegenContext,
    cfg: &mut Cfg,
    bb: BasicBlock,
    ptr: Value,
    index: Value,
) -> LocalBinding {
    let (element_layout, count) = element_layout_and_count(instance);

    if count != 0 && element_layout.layout.size.bytes() != 0 {
        let (_, data) = cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, ptr, 2);
        let (_, result) =
            cfg.add_stmt_op_element_ptr(bb, BlockPosition::Append, data.into(), index);

        result
    } else {
        let ty = cx.ty_and_layout_resolve(&element_layout);
        let (_, result) = cfg.add_stmt_op_alloca(bb, BlockPosition::Append, ty);

        result
    }
}

fn define_array_iter_new(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);
    let abi = instance.fn_abi().unwrap();
    let (element_layout, count) = element_layout_and_count(instance);
    let has_payload = count != 0 && element_layout.layout.size.bytes() != 0;

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg.get_function_body(function).unwrap();
    let bb = body.entry_block();
    let args = body.argument_values().to_vec();

    let ty = cx.ty_and_layout_resolve(&TyAndLayout::expect_from_ty(abi.ret.ty));
    let (_, ptr) = cfg.add_stmt_op_alloca(bb, BlockPosition::Append, ty);

    for (field, value) in [(0, 0), (1, count)] {
        let (_, field_ptr) =
            cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, ptr.into(), field);

        cfg.add_stmt_op_store(bb, BlockPosition::Append, field_ptr.into(), value.into());
    }

    if has_payload {
        let array = argument(cx, &mut cfg, bb, &abi, &args, 0).unwrap();
        let (_, data) = cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, ptr.into(), 2);

        cfg.add_stmt_op_store(bb, BlockPosition::Append, data.into(), array);
    }

    let (_, result) = cfg.add_stmt_op_load(bb, BlockPosition::Append, ptr.into());

    return_value(&mut cfg, bb, &abi, &args, Some(result.into()));
}

fn define_array_iter_empty(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);
    let abi = instance.fn_abi().unwrap();
    let ty = cx.ty_and_layout_resolve(&TyAndLayout::expect_from_ty(abi.ret.ty));

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg.get_function_body(function).unwrap();
    let bb = body.entry_block();
    let args = body.argument_values().to_vec();

    let (_, ptr) = cfg.add_stmt_op_alloca(bb, BlockPosition::Append, ty);

    for field in 0..2 {
        let (_, field_ptr) =
            cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, ptr.into(), field);

        cfg.add_stmt_op_store(bb, BlockPosition::Append, field_ptr.into(), 0u32.into());
    }

    let (_, result) = cfg.add_stmt_op_load(bb, BlockPosition::Append, ptr.into());

    return_value(&mut cfg, bb, &abi, &args, Some(result.into()));
}

fn define_array_iter_start_ref(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);
    let abi = instance.fn_abi().unwrap();

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg.get_function_body(function).unwrap();
    let bb = body.entry_block();
    let args = body.argument_values().to_vec();

    let ptr = argument(cx, &mut cfg, bb, &abi, &args, 0).unwrap();
    let (_, result) = cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, ptr, 0);

    return_value(&mut cfg, bb, &abi, &args, Some(result.into()));
}

fn define_array_iter_end_ref(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);
    let abi = instance.fn_abi().unwrap();

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg.get_function_body(function).unwrap();
    let bb = body.entry_block();
    let args = body.argument_values().to_vec();

    let ptr = argument(cx, &mut cfg, bb, &abi, &args, 0).unwrap();
    let (_, result) = cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, ptr, 1);

    return_value(&mut cfg, bb, &abi, &args, Some(result.into()));
}

fn define_array_iter_take(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);
    let abi = instance.fn_abi().unwrap();

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg.get_function_body(function).unwrap();
    let bb = body.entry_block();
    let args = body.argument_values().to_vec();

    let ptr = argument(cx, &mut cfg, bb, &abi, &args, 0).unwrap();
    let index = argument(cx, &mut cfg, bb, &abi, &args, 1).unwrap();
    let element_ptr = element_ptr(instance, cx, &mut cfg, bb, ptr, index);

    let result = if matches!(abi.ret.mode, PassMode::Ignore) {
        None
    } else {
        let (_, result) = cfg.add_stmt_op_load(bb, BlockPosition::Append, element_ptr.into());

        Some(result.into())
    };

    return_value(&mut cfg, bb, &abi, &args, result);
}

fn define_array_iter_put(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);
    let abi = instance.fn_abi().unwrap();

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg.get_function_body(function).unwrap();
    let bb = body.entry_block();
    let args = body.argument_values().to_vec();

    let ptr = argument(cx, &mut cfg, bb, &abi, &args, 0).unwrap();
    let index = argument(cx, &mut cfg, bb, &abi, &args, 1).unwrap();
    let element_ptr = element_ptr(instance, cx, &mut cfg, bb, ptr, index);

    if let Some(value) = argument(cx, &mut cfg, bb, &abi, &args, 2) {
        cfg.add_stmt_op_store(bb, BlockPosition::Append, element_ptr.into(), value);
    }

    return_value(&mut cfg, bb, &abi, &args, None);
}

fn define_array_iter_get_ref(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);
    let abi = instance.fn_abi().unwrap();

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg.get_function_body(function).unwrap();
    let bb = body.entry_block();
    let args = body.argument_values().to_vec();

    let ptr = argument(cx, &mut cfg, bb, &abi, &args, 0).unwrap();
    let index = argument(cx, &mut cfg, bb, &abi, &args, 1).unwrap();
    let result = element_ptr(instance, cx, &mut cfg, bb, ptr, index);

    return_value(&mut cfg, bb, &abi, &args, Some(result.into()));
}

fn define_array_iter_slice(instance: Instance, cx: &CodegenContext) {
    let function = cx.get_fn(&instance);
    let abi = instance.fn_abi().unwrap();
    let (element_layout, count) = element_layout_and_count(instance);
    let has_payload = count != 0 && element_layout.layout.size.bytes() != 0;

    let mut cfg = cx.cfg.borrow_mut();
    let body = cfg.get_function_body(function).unwrap();
    let bb = body.entry_block();
    let args = body.argument_values().to_vec();

    let ptr = argument(cx, &mut cfg, bb, &abi, &args, 0).unwrap();
    let start = field_load(&mut cfg, bb, ptr, 0);
    let end = field_load(&mut cfg, bb, ptr, 1);

    let slice_ptr = if has_payload {
        let (_, data) = cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, ptr, 2);
        let (_, result) =
            cfg.add_stmt_op_offset_slice(bb, BlockPosition::Append, data.into(), start);

        result
    } else {
        // For zero-sized arrays we don't store element data. We create a dummy alloca to produce
        // a result pointer of the expected type, but note that dereferencing this pointer is UB.
        // Fortunately, Rust should never generate any such operations for zero-sized arrays.
        let array_ty = Ty::try_new_array(element_layout.ty, 0).unwrap();
        let ty = cx.ty_and_layout_resolve(&TyAndLayout::expect_from_ty(array_ty));
        let (_, data) = cfg.add_stmt_op_alloca(bb, BlockPosition::Append, ty);
        let (_, result) =
            cfg.add_stmt_op_offset_slice(bb, BlockPosition::Append, data.into(), 0u32.into());

        result
    };

    let (_, len) =
        cfg.add_stmt_op_binary(bb, BlockPosition::Append, BinaryOperator::Sub, end, start);
    let ty = cx.ty_and_layout_resolve(&TyAndLayout::expect_from_ty(abi.ret.ty));
    let (_, pair) = cfg.add_stmt_op_alloca(bb, BlockPosition::Append, ty);
    let (_, data_ptr) = cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, pair.into(), 0);

    cfg.add_stmt_op_store(bb, BlockPosition::Append, data_ptr.into(), slice_ptr.into());

    let (_, len_ptr) = cfg.add_stmt_op_field_ptr(bb, BlockPosition::Append, pair.into(), 1);

    cfg.add_stmt_op_store(bb, BlockPosition::Append, len_ptr.into(), len.into());

    let (_, result) = cfg.add_stmt_op_load(bb, BlockPosition::Append, pair.into());

    return_value(&mut cfg, bb, &abi, &args, Some(result.into()));
}
