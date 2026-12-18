use std::num::NonZero;

use risl_macros::gpu;

pub mod chain;
pub mod cycle;
pub mod enumerate;
pub mod filter;
pub mod flat_map;
pub mod flatten;
pub mod peekable;
pub mod range;
pub mod range_legacy;
pub mod skip;
pub mod step;
pub mod take;
pub mod zip;

// ExactSizeIterator requires size_hint to return the exact length. Omit core's defensive
// assertion of that contract, since RISL cannot panic.
#[gpu]
#[cfg_attr(rislc, rislc::core_shim("core::iter::ExactSizeIterator::len"))]
pub fn exact_size_iterator_len<I>(iter: &I) -> usize
where
    I: ExactSizeIterator + ?Sized,
{
    iter.size_hint().0
}

// The body of this shim is identical to the body of the regular Rust `core` version. We still have
// to shim this function, because of MIR optimizations performed by rustc when compiling core/std.
// In this particular case, it will inline NonZero::new, which exposes a transmute that rislc cannot
// handle. Though rislc itself disables certain MIR optimizations like inlining to avoid this
// problem, the `core` library comes precompiled. Hence the need for a shim, despite the identical
// implementation.
#[gpu]
#[cfg_attr(rislc, rislc::core_shim("core::iter::Iterator::advance_by"))]
pub fn iterator_advance_by<I>(iter: &mut I, n: usize) -> Result<(), NonZero<usize>>
where
    I: Iterator + ?Sized,
{
    /// Helper trait to specialize `advance_by` via `try_fold` for `Sized` iterators.
    trait SpecAdvanceBy {
        fn spec_advance_by(&mut self, n: usize) -> Result<(), NonZero<usize>>;
    }

    impl<I: Iterator + ?Sized> SpecAdvanceBy for I {
        default fn spec_advance_by(&mut self, n: usize) -> Result<(), NonZero<usize>> {
            for i in 0..n {
                if self.next().is_none() {
                    // SAFETY: `i` is always less than `n`.
                    return Err(unsafe { NonZero::new_unchecked(n - i) });
                }
            }
            Ok(())
        }
    }

    impl<I: Iterator> SpecAdvanceBy for I {
        fn spec_advance_by(&mut self, n: usize) -> Result<(), NonZero<usize>> {
            let Some(n) = NonZero::new(n) else {
                return Ok(());
            };

            let res = self.try_fold(n, |n, _| NonZero::new(n.get() - 1));

            match res {
                None => Ok(()),
                Some(n) => Err(n),
            }
        }
    }

    iter.spec_advance_by(n)
}

// As with advance_by above, precompiled core can inline NonZero construction here.
#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("core::iter::DoubleEndedIterator::advance_back_by")
)]
pub fn double_ended_iterator_advance_back_by<I>(
    iter: &mut I,
    n: usize,
) -> Result<(), NonZero<usize>>
where
    I: DoubleEndedIterator + ?Sized,
{
    let mut i = 0;

    while i < n {
        if iter.next_back().is_none() {
            // SAFETY: `i` is always less than `n`.
            return Err(unsafe { NonZero::new_unchecked(n - i) });
        }

        i += 1;
    }

    Ok(())
}

// Core can inline advance_back_by while retaining a call to this specialization helper.
#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim(
        "<I as core::iter::DoubleEndedIterator::advance_back_by::SpecAdvanceBackBy>::spec_advance_back_by"
    )
)]
pub fn double_ended_iterator_spec_advance_back_by<I>(
    iter: &mut I,
    n: usize,
) -> Result<(), NonZero<usize>>
where
    I: DoubleEndedIterator + ?Sized,
{
    double_ended_iterator_advance_back_by(iter, n)
}
