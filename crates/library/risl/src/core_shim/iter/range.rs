use std::iter::Step;
use std::num::NonZero;
use std::ops::{Range, RangeInclusive};

use risl_macros::gpu;

// Recompile these methods so NonZero construction uses our shims rather than the
// unsupported transmutes already inlined into precompiled core.
#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim(
        "core::iter::range::<impl core::iter::Iterator for core::ops::Range<A>>::advance_by"
    )
)]
pub fn range_advance_by<A: Step>(iter: &mut Range<A>, n: usize) -> Result<(), NonZero<usize>> {
    let steps = Step::steps_between(&iter.start, &iter.end);
    let available = steps.1.unwrap_or(steps.0);
    let taken = available.min(n);

    iter.start = Step::forward(iter.start.clone(), taken);

    NonZero::new(n - taken).map_or(Ok(()), Err)
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim(
        "core::iter::range::<impl core::iter::DoubleEndedIterator for core::ops::Range<A>>::advance_back_by"
    )
)]
pub fn range_advance_back_by<A: Step>(iter: &mut Range<A>, n: usize) -> Result<(), NonZero<usize>> {
    let steps = Step::steps_between(&iter.start, &iter.end);
    let available = steps.1.unwrap_or(steps.0);
    let taken = available.min(n);

    iter.end = Step::backward(iter.end.clone(), taken);

    NonZero::new(n - taken).map_or(Ok(()), Err)
}

// RISL's supported integer ranges have representable lengths, making the lower
// size bound exact. Avoid core's unsupported count-overflow panic path.
#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim(
        "core::iter::range::<impl core::iter::Iterator for core::ops::Range<A>>::count"
    )
)]
pub fn range_count<A: Step>(iter: Range<A>) -> usize {
    iter.size_hint().0
}

// Avoid core's unsupported count-overflow panic path. Return the exact count
// when representable and saturate on overflow.
#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim(
        "core::iter::range::<impl core::iter::Iterator for core::ops::RangeInclusive<A>>::count"
    )
)]
pub fn range_inclusive_count<A: Step>(iter: RangeInclusive<A>) -> usize {
    iter.size_hint().0
}
