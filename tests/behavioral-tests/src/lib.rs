#![feature(
    core_intrinsics,
    stmt_expr_attributes,
    array_into_iter_constructors,
    maybe_uninit_array_assume_init,
    maybe_uninit_uninit_array_transpose,
    macro_metavar_expr,
    iter_advance_by,
    iter_intersperse,
    iter_is_partitioned,
    iter_partition_in_place,
    iter_order_by,
    iterator_try_collect,
    iterator_try_reduce,
    try_find,
    step_trait,
    exact_size_is_empty,
    new_range_api,
    new_range_remainder,
    range_into_bounds,
    result_option_map_or_default,
    option_zip,
    option_reduce,
    option_into_flat_iter,
    try_trait_v2,
    try_trait_v2_yeet,
    never_type,
    unwrap_infallible
)]

mod adt;
mod array;
mod assume;
mod closure;
mod cmp;
mod condition_partial_initialization;
mod enum_constant_copy_merge;
mod enum_result;
mod iter;
mod mem;
mod nested_mergable_control_flow;
mod num;
mod ops;
mod option;
mod range;
mod resource_wrapper_aliases;
mod result;
mod shader_io;
mod slice;
mod switch_int;
mod unreachable_function_call;
mod variable_pointer;
mod while_loop;
mod workgroup_wrapper_aliases;
