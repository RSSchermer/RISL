//! Shims for `core::array::IntoIter`, the by-value array iterator.

use std::array::IntoIter;
use std::num::NonZero;
use std::ops::{ControlFlow, Try};

use risl_macros::gpu;

use crate::intrinsic;

#[gpu]
fn iter_len<T, const N: usize>(iter: &IntoIter<T, N>) -> usize {
    unsafe {
        let start = *intrinsic::array_iter_start(iter);
        let end = *intrinsic::array_iter_end(iter);

        end - start
    }
}

#[gpu]
fn iter_next<T, const N: usize>(iter: &mut IntoIter<T, N>) -> Option<T> {
    unsafe {
        let start = *intrinsic::array_iter_start(iter);
        let end = *intrinsic::array_iter_end(iter);

        if start < end {
            *intrinsic::array_iter_start_mut(iter) = start + 1;

            Some(intrinsic::array_iter_take(iter, start))
        } else {
            None
        }
    }
}

#[gpu]
fn iter_next_back<T, const N: usize>(iter: &mut IntoIter<T, N>) -> Option<T> {
    unsafe {
        let start = *intrinsic::array_iter_start(iter);
        let end = *intrinsic::array_iter_end(iter);

        if start < end {
            let index = end - 1;

            *intrinsic::array_iter_end_mut(iter) = index;

            Some(intrinsic::array_iter_take(iter, index))
        } else {
            None
        }
    }
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("core::array::iter::<impl core::iter::IntoIterator for [T; N]>::into_iter")
)]
pub fn array_into_iter<T, const N: usize>(array: [T; N]) -> IntoIter<T, N> {
    unsafe { intrinsic::array_iter_new(array) }
}

#[gpu]
#[cfg_attr(rislc, rislc::core_shim("core::array::IntoIter::<T, N>::new"))]
#[allow(deprecated)]
pub fn array_into_iter_new<T, const N: usize>(array: [T; N]) -> IntoIter<T, N> {
    unsafe { intrinsic::array_iter_new(array) }
}

#[gpu]
#[cfg_attr(rislc, rislc::core_shim("core::array::IntoIter::<T, N>::empty"))]
pub fn array_into_iter_empty<T, const N: usize>() -> IntoIter<T, N> {
    unsafe { intrinsic::array_iter_empty() }
}

#[gpu]
#[cfg_attr(rislc, rislc::core_shim("core::array::IntoIter::<T, N>::as_slice"))]
pub fn array_into_iter_as_slice<T, const N: usize>(iter: &IntoIter<T, N>) -> &[T] {
    unsafe { intrinsic::array_iter_slice(iter) }
}

#[gpu]
#[cfg_attr(rislc, rislc::core_shim("core::array::IntoIter::<T, N>::as_mut_slice"))]
pub fn array_into_iter_as_mut_slice<T, const N: usize>(iter: &mut IntoIter<T, N>) -> &mut [T] {
    unsafe { intrinsic::array_iter_slice_mut(iter) }
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::array::IntoIter<T, N> as core::default::Default>::default")
)]
pub fn array_into_iter_default<T, const N: usize>() -> IntoIter<T, N> {
    unsafe { intrinsic::array_iter_empty() }
}

// Only the live elements are cloned (into slots `0..k`), exactly like core. Dead slots are never
// read.
#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::array::IntoIter<T, N> as core::clone::Clone>::clone")
)]
pub fn array_into_iter_clone<T: Clone, const N: usize>(iter: &IntoIter<T, N>) -> IntoIter<T, N> {
    unsafe {
        let mut new: IntoIter<T, N> = intrinsic::array_iter_empty();
        let start = *intrinsic::array_iter_start(iter);
        let end = *intrinsic::array_iter_end(iter);
        let mut src = start;
        let mut dst = 0;

        while src < end {
            let value = intrinsic::array_iter_get_ref(iter, src).clone();

            intrinsic::array_iter_put(&mut new, dst, value);
            dst += 1;

            // We update `end` every iteration, rather than once at the end, to ensure the `end` is
            // correct, even if the `clone` call above panics and unwinds. We do this even though
            // RISL currently does not support panicking, as we may add panic support in the future
            // for specific backends, and I anticipate it would be easy to forget to adjust this
            // behavior.
            *intrinsic::array_iter_end_mut(&mut new) = dst;
            src += 1;
        }

        new
    }
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::array::IntoIter<T, N> as core::ops::Drop>::drop")
)]
pub fn array_into_iter_drop<T, const N: usize>(iter: &mut IntoIter<T, N>) {
    while let Some(_) = iter_next(iter) {}
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::array::IntoIter<T, N> as core::iter::Iterator>::next")
)]
pub fn array_into_iter_iterator_next<T, const N: usize>(iter: &mut IntoIter<T, N>) -> Option<T> {
    iter_next(iter)
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::array::IntoIter<T, N> as core::iter::Iterator>::size_hint")
)]
pub fn array_into_iter_iterator_size_hint<T, const N: usize>(
    iter: &IntoIter<T, N>,
) -> (usize, Option<usize>) {
    let len = iter_len(iter);

    (len, Some(len))
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::array::IntoIter<T, N> as core::iter::Iterator>::fold")
)]
pub fn array_into_iter_iterator_fold<T, const N: usize, B, F>(
    mut iter: IntoIter<T, N>,
    init: B,
    mut f: F,
) -> B
where
    F: FnMut(B, T) -> B,
{
    let mut acc = init;

    while let Some(value) = iter_next(&mut iter) {
        acc = f(acc, value);
    }

    // Any remaining elements are dropped together with `iter`.
    acc
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::array::IntoIter<T, N> as core::iter::Iterator>::try_fold")
)]
pub fn array_into_iter_iterator_try_fold<T, const N: usize, B, F, R>(
    iter: &mut IntoIter<T, N>,
    init: B,
    mut f: F,
) -> R
where
    F: FnMut(B, T) -> R,
    R: Try<Output = B>,
{
    let mut acc = init;

    while let Some(value) = iter_next(iter) {
        match f(acc, value).branch() {
            ControlFlow::Continue(next) => acc = next,
            ControlFlow::Break(residual) => return R::from_residual(residual),
        }
    }

    R::from_output(acc)
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::array::IntoIter<T, N> as core::iter::Iterator>::count")
)]
pub fn array_into_iter_iterator_count<T, const N: usize>(iter: IntoIter<T, N>) -> usize {
    iter_len(&iter)
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::array::IntoIter<T, N> as core::iter::Iterator>::last")
)]
pub fn array_into_iter_iterator_last<T, const N: usize>(mut iter: IntoIter<T, N>) -> Option<T> {
    iter_next_back(&mut iter)
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::array::IntoIter<T, N> as core::iter::Iterator>::advance_by")
)]
pub fn array_into_iter_iterator_advance_by<T, const N: usize>(
    iter: &mut IntoIter<T, N>,
    n: usize,
) -> Result<(), NonZero<usize>> {
    let advance = usize::min(n, iter_len(iter));
    let rem = n - advance;

    let mut i = 0;

    while i < advance {
        let _ = iter_next(iter);

        i += 1;
    }

    if rem == 0 {
        Ok(())
    } else {
        // SAFETY: the condition guards against zero values
        unsafe { Err(NonZero::new_unchecked(rem)) }
    }
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim(
        "<core::array::IntoIter<T, N> as core::iter::Iterator>::__iterator_get_unchecked"
    )
)]
pub unsafe fn array_into_iter_iterator_get_unchecked<T, const N: usize>(
    iter: &mut IntoIter<T, N>,
    index: usize,
) -> T {
    unsafe {
        let start = *intrinsic::array_iter_start(iter);

        // Mirrors core: the live range is not advanced (this is only used for `Copy` types).
        intrinsic::array_iter_take(iter, start + index)
    }
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim(
        "<core::array::IntoIter<T, N> as core::iter::DoubleEndedIterator>::next_back"
    )
)]
pub fn array_into_iter_double_ended_iterator_next_back<T, const N: usize>(
    iter: &mut IntoIter<T, N>,
) -> Option<T> {
    iter_next_back(iter)
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::array::IntoIter<T, N> as core::iter::DoubleEndedIterator>::rfold")
)]
pub fn array_into_iter_double_ended_iterator_rfold<T, const N: usize, B, F>(
    mut iter: IntoIter<T, N>,
    init: B,
    mut f: F,
) -> B
where
    F: FnMut(B, T) -> B,
{
    let mut acc = init;

    while let Some(value) = iter_next_back(&mut iter) {
        acc = f(acc, value);
    }

    acc
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim(
        "<core::array::IntoIter<T, N> as core::iter::DoubleEndedIterator>::try_rfold"
    )
)]
pub fn array_into_iter_double_ended_iterator_try_rfold<T, const N: usize, B, F, R>(
    iter: &mut IntoIter<T, N>,
    init: B,
    mut f: F,
) -> R
where
    F: FnMut(B, T) -> R,
    R: Try<Output = B>,
{
    let mut acc = init;

    while let Some(value) = iter_next_back(iter) {
        match f(acc, value).branch() {
            ControlFlow::Continue(next) => acc = next,
            ControlFlow::Break(residual) => return R::from_residual(residual),
        }
    }

    R::from_output(acc)
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim(
        "<core::array::IntoIter<T, N> as core::iter::DoubleEndedIterator>::advance_back_by"
    )
)]
pub fn array_into_iter_double_ended_iterator_advance_back_by<T, const N: usize>(
    iter: &mut IntoIter<T, N>,
    n: usize,
) -> Result<(), NonZero<usize>> {
    let advance = usize::min(n, iter_len(iter));
    let rem = n - advance;

    let mut i = 0;

    while i < advance {
        let _ = iter_next_back(iter);

        i += 1;
    }

    if rem == 0 {
        Ok(())
    } else {
        // SAFETY: the condition guards against zero values
        unsafe { Err(NonZero::new_unchecked(rem)) }
    }
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::array::IntoIter<T, N> as core::iter::ExactSizeIterator>::len")
)]
pub fn array_into_iter_exact_size_iterator_len<T, const N: usize>(iter: &IntoIter<T, N>) -> usize {
    iter_len(iter)
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::array::IntoIter<T, N> as core::iter::ExactSizeIterator>::is_empty")
)]
pub fn array_into_iter_exact_size_iterator_is_empty<T, const N: usize>(
    iter: &IntoIter<T, N>,
) -> bool {
    iter_len(iter) == 0
}
