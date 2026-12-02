use std::iter::{Skip, TrustedRandomAccessNoCoerce};
use std::num::NonZero;
use std::ops::{ControlFlow, Try};

use risl_macros::gpu;

use crate::intrinsic;

// Precompiled core inlines NonZero construction into these methods, exposing unsupported
// transmutes. Copy the core algorithms so those calls use our NonZero shims instead.
#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::iter::Skip<I> as core::iter::Iterator>::advance_by")
)]
pub fn skip_advance_by<I>(iter: &mut Skip<I>, mut n: usize) -> Result<(), NonZero<usize>>
where
    I: Iterator,
{
    let skip_inner = *unsafe { intrinsic::skip_n_mut(iter) };
    let skip_and_advance = skip_inner.saturating_add(n);

    let remainder = match unsafe { intrinsic::skip_iter_mut(iter) }.advance_by(skip_and_advance) {
        Ok(()) => 0,
        Err(n) => n.get(),
    };
    let advanced_inner = skip_and_advance - remainder;
    n -= advanced_inner.saturating_sub(skip_inner);

    let skip = unsafe { intrinsic::skip_n_mut(iter) };
    *skip = skip.saturating_sub(advanced_inner);

    // skip_and_advance may have saturated.
    if remainder == 0 && n > 0 {
        n = match unsafe { intrinsic::skip_iter_mut(iter) }.advance_by(n) {
            Ok(()) => 0,
            Err(n) => n.get(),
        };
    }

    NonZero::new(n).map_or(Ok(()), Err)
}

// Recompile the prefix loop so range iteration uses our Step shims rather than
// UB-check machinery already inlined into precompiled core.
#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::iter::Skip<I> as core::iter::Iterator>::__iterator_get_unchecked")
)]
pub unsafe fn skip_iterator_get_unchecked<I>(iter: &mut Skip<I>, idx: usize) -> I::Item
where
    I: Iterator + TrustedRandomAccessNoCoerce,
{
    let n = *unsafe { intrinsic::skip_n_mut(iter) };
    let inner = unsafe { intrinsic::skip_iter_mut(iter) };

    // SAFETY: the caller guarantees a valid unchecked index. Index zero permits
    // visiting the skipped prefix once, before accessing the first yielded item.
    unsafe {
        if I::MAY_HAVE_SIDE_EFFECT && idx == 0 {
            for skipped_idx in 0..n {
                drop(inner.__iterator_get_unchecked(skipped_idx));
            }
        }

        inner.__iterator_get_unchecked(idx + n)
    }
}

// Core also inlines the assertion-bearing default len into its reverse methods.
// Recompile these bodies so len can resolve to our assertion-free shim.
#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::iter::Skip<I> as core::iter::DoubleEndedIterator>::next_back")
)]
pub fn skip_next_back<I>(iter: &mut Skip<I>) -> Option<I::Item>
where
    I: DoubleEndedIterator + ExactSizeIterator,
{
    if iter.len() > 0 {
        unsafe { intrinsic::skip_iter_mut(iter) }.next_back()
    } else {
        None
    }
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::iter::Skip<I> as core::iter::DoubleEndedIterator>::nth_back")
)]
pub fn skip_nth_back<I>(iter: &mut Skip<I>, n: usize) -> Option<I::Item>
where
    I: DoubleEndedIterator + ExactSizeIterator,
{
    let len = iter.len();
    let inner = unsafe { intrinsic::skip_iter_mut(iter) };

    if n < len {
        inner.nth_back(n)
    } else {
        if len > 0 {
            inner.nth_back(len - 1);
        }

        None
    }
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::iter::Skip<I> as core::iter::DoubleEndedIterator>::try_rfold")
)]
pub fn skip_try_rfold<I, Acc, Fold, R>(iter: &mut Skip<I>, init: Acc, mut fold: Fold) -> R
where
    I: DoubleEndedIterator + ExactSizeIterator,
    Fold: FnMut(Acc, I::Item) -> R,
    R: Try<Output = Acc>,
{
    let mut n = iter.len();

    if n == 0 {
        return R::from_output(init);
    }

    let result = unsafe { intrinsic::skip_iter_mut(iter) }.try_rfold(init, move |acc, value| {
        n -= 1;

        let result = fold(acc, value);

        if n == 0 {
            ControlFlow::Break(result)
        } else {
            match result.branch() {
                ControlFlow::Continue(value) => ControlFlow::Continue(value),
                ControlFlow::Break(residual) => ControlFlow::Break(R::from_residual(residual)),
            }
        }
    });

    match result {
        ControlFlow::Continue(value) => R::from_output(value),
        ControlFlow::Break(result) => result,
    }
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::iter::Skip<I> as core::iter::DoubleEndedIterator>::advance_back_by")
)]
pub fn skip_advance_back_by<I>(iter: &mut Skip<I>, n: usize) -> Result<(), NonZero<usize>>
where
    I: DoubleEndedIterator + ExactSizeIterator,
{
    let min = std::cmp::min(iter.len(), n);

    // The ExactSizeIterator contract guarantees that advancing by at most len succeeds.
    // Omit core's defensive assertion of that contract, since RISL cannot panic.
    let _ = unsafe { intrinsic::skip_iter_mut(iter) }.advance_back_by(min);

    NonZero::new(n - min).map_or(Ok(()), Err)
}
