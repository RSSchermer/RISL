use risl_macros::gpu;

// Precompiled core's checked/unchecked arithmetic pulls unsupported operations into these
// methods. Wrapping arithmetic gives the same result for every valid Step call.

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<u32 as core::iter::Step>::forward_unchecked")
)]
pub unsafe fn u32_step_forward_unchecked(start: u32, count: usize) -> u32 {
    start.wrapping_add(count as u32)
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<u32 as core::iter::Step>::backward_unchecked")
)]
pub unsafe fn u32_step_backward_unchecked(start: u32, count: usize) -> u32 {
    start.wrapping_sub(count as u32)
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<i32 as core::iter::Step>::forward_unchecked")
)]
pub unsafe fn i32_step_forward_unchecked(start: i32, count: usize) -> i32 {
    start.wrapping_add(count as i32)
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<i32 as core::iter::Step>::backward_unchecked")
)]
pub unsafe fn i32_step_backward_unchecked(start: i32, count: usize) -> i32 {
    start.wrapping_sub(count as i32)
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<usize as core::iter::Step>::forward_unchecked")
)]
pub unsafe fn usize_step_forward_unchecked(start: usize, count: usize) -> usize {
    start.wrapping_add(count)
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<usize as core::iter::Step>::backward_unchecked")
)]
pub unsafe fn usize_step_backward_unchecked(start: usize, count: usize) -> usize {
    start.wrapping_sub(count)
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<isize as core::iter::Step>::forward_unchecked")
)]
pub unsafe fn isize_step_forward_unchecked(start: isize, count: usize) -> isize {
    start.wrapping_add(count as isize)
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<isize as core::iter::Step>::backward_unchecked")
)]
pub unsafe fn isize_step_backward_unchecked(start: isize, count: usize) -> isize {
    start.wrapping_sub(count as isize)
}
