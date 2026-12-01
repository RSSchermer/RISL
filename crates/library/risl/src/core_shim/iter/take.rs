use std::iter::{Take, TrustedRandomAccess};
use std::num::NonZero;

use risl_macros::gpu;

use crate::intrinsic;

// The core implementation of fold and for_each includes a specialization for TrustedRandomAccess
// iterators, that invokes some UB-check machinery in the Step trait we don't support. Copy this
// specialization implementation here, so that it uses our Step shims.
#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::iter::Take<I> as core::iter::Iterator>::fold")
)]
pub fn take_fold<I, B, F>(iter: Take<I>, init: B, f: F) -> B
where
    I: Iterator,
    F: FnMut(B, I::Item) -> B,
{
    iter.spec_fold(init, f)
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::iter::Take<I> as core::iter::Iterator>::for_each")
)]
pub fn take_for_each<I, F>(iter: Take<I>, f: F)
where
    I: Iterator,
    F: FnMut(I::Item),
{
    iter.spec_for_each(f)
}

#[gpu]
trait SpecTake: Iterator {
    fn spec_fold<B, F>(self, init: B, f: F) -> B
    where
        Self: Sized,
        F: FnMut(B, Self::Item) -> B;

    fn spec_for_each<F: FnMut(Self::Item)>(self, f: F);
}

#[gpu]
impl<I: Iterator> SpecTake for Take<I> {
    default fn spec_fold<B, F>(mut self, init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        // An always-Some result replaces core's private NeverShortCircuit wrapper.
        // SAFETY: the folding closure never returns None, so try_fold cannot return None.
        unsafe {
            self.try_fold(init, |acc, value| Some(f(acc, value)))
                .unwrap_unchecked()
        }
    }

    default fn spec_for_each<F: FnMut(Self::Item)>(mut self, mut f: F) {
        let remaining = *unsafe { intrinsic::take_n_mut(&mut self) };

        if remaining > 0 {
            unsafe { intrinsic::take_iter_mut(&mut self) }.try_fold(
                remaining - 1,
                |more, value| {
                    f(value);
                    more.checked_sub(1)
                },
            );
        }
    }
}

#[gpu]
impl<I: Iterator + TrustedRandomAccess> SpecTake for Take<I> {
    fn spec_fold<B, F>(mut self, init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        let mut acc = init;
        let n = *unsafe { intrinsic::take_n_mut(&mut self) };
        let inner = unsafe { intrinsic::take_iter_mut(&mut self) };
        let end = n.min(inner.size());

        for i in 0..end {
            // SAFETY: i < end <= inner.size() and the iterator is discarded afterward.
            let value = unsafe { inner.__iterator_get_unchecked(i) };
            acc = f(acc, value);
        }

        acc
    }

    fn spec_for_each<F: FnMut(Self::Item)>(mut self, mut f: F) {
        let n = *unsafe { intrinsic::take_n_mut(&mut self) };
        let inner = unsafe { intrinsic::take_iter_mut(&mut self) };
        let end = n.min(inner.size());

        for i in 0..end {
            // SAFETY: i < end <= inner.size() and the iterator is discarded afterward.
            let value = unsafe { inner.__iterator_get_unchecked(i) };
            f(value);
        }
    }
}

// Precompiled core inlines NonZero construction and access into these methods, exposing
// unsupported transmutes. Copy the core algorithms so those calls use our NonZero shims.
#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::iter::Take<I> as core::iter::Iterator>::advance_by")
)]
pub fn take_advance_by<I>(iter: &mut Take<I>, n: usize) -> Result<(), NonZero<usize>>
where
    I: Iterator,
{
    let min = std::cmp::min(*unsafe { intrinsic::take_n_mut(iter) }, n);
    let rem = match unsafe { intrinsic::take_iter_mut(iter) }.advance_by(min) {
        Ok(()) => 0,
        Err(rem) => rem.get(),
    };
    let advanced = min - rem;
    *unsafe { intrinsic::take_n_mut(iter) } -= advanced;

    NonZero::new(n - advanced).map_or(Ok(()), Err)
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::iter::Take<I> as core::iter::DoubleEndedIterator>::advance_back_by")
)]
pub fn take_advance_back_by<I>(iter: &mut Take<I>, n: usize) -> Result<(), NonZero<usize>>
where
    I: DoubleEndedIterator + ExactSizeIterator,
{
    // Discard the suffix outside the taken prefix before fulfilling the request.
    let len = unsafe { intrinsic::take_iter_mut(iter) }.len();
    let trim_inner = len.saturating_sub(*unsafe { intrinsic::take_n_mut(iter) });
    let advance_by = trim_inner.saturating_add(n);

    let remainder = match unsafe { intrinsic::take_iter_mut(iter) }.advance_back_by(advance_by) {
        Ok(()) => 0,
        Err(rem) => rem.get(),
    };
    let advanced_by_inner = advance_by - remainder;
    let advanced_by = advanced_by_inner - trim_inner;
    *unsafe { intrinsic::take_n_mut(iter) } -= advanced_by;

    NonZero::new(n - advanced_by).map_or(Ok(()), Err)
}
