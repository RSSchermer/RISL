use std::iter::Step;
use std::num::NonZero;
use std::range::{RangeInclusiveIter, RangeIter};

use risl_macros::gpu;

// The precompiled versions of these methods inline the NonZero::new call, resulting in transmutes
// we don't support in RISL. These shims force the use of our shimmed version of NonZero::new.

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::range::RangeIter<A> as core::iter::Iterator>::advance_by")
)]
pub fn range_iter_advance_by<A: Step>(
    iter: &mut RangeIter<A>,
    n: usize,
) -> Result<(), NonZero<usize>> {
    let steps = iter.size_hint();
    let available = steps.1.unwrap_or(steps.0);
    let taken = available.min(n);

    if taken > 0 {
        iter.nth(taken - 1);
    }

    NonZero::new(n - taken).map_or(Ok(()), Err)
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim(
        "<core::range::RangeIter<A> as core::iter::DoubleEndedIterator>::advance_back_by"
    )
)]
pub fn range_iter_advance_back_by<A: Step>(
    iter: &mut RangeIter<A>,
    n: usize,
) -> Result<(), NonZero<usize>> {
    let steps = iter.size_hint();
    let available = steps.1.unwrap_or(steps.0);
    let taken = available.min(n);

    if taken > 0 {
        iter.nth_back(taken - 1);
    }

    NonZero::new(n - taken).map_or(Ok(()), Err)
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::range::RangeInclusiveIter<A> as core::iter::Iterator>::advance_by")
)]
pub fn range_inclusive_iter_advance_by<A: Step>(
    iter: &mut RangeInclusiveIter<A>,
    n: usize,
) -> Result<(), NonZero<usize>> {
    let steps = iter.size_hint();
    let available = steps.1.unwrap_or(steps.0);
    let taken = available.min(n);

    if taken > 0 {
        iter.nth(taken - 1);
    }

    NonZero::new(n - taken).map_or(Ok(()), Err)
}
