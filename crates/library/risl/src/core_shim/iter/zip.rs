use std::iter::{TrustedRandomAccess, TrustedRandomAccessNoCoerce, Zip};

use risl_macros::gpu;

use crate::intrinsic;

// Copy `core`'s fold algorithms so range iteration uses our Step shims rather than UB-check
// machinery already inlined into precompiled `core`.
#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::iter::Zip<A, B> as core::iter::Iterator>::fold")
)]
pub fn zip_fold<A, B, Acc, F>(iter: Zip<A, B>, init: Acc, f: F) -> Acc
where
    A: Iterator,
    B: Iterator,
    F: FnMut(Acc, (A::Item, B::Item)) -> Acc,
{
    iter.spec_fold(init, f)
}

#[gpu]
trait SpecZip: Iterator {
    fn spec_fold<Acc, F>(self, init: Acc, f: F) -> Acc
    where
        Self: Sized,
        F: FnMut(Acc, Self::Item) -> Acc;
}

#[gpu]
impl<A: Iterator, B: Iterator> SpecZip for Zip<A, B> {
    default fn spec_fold<Acc, F>(mut self, init: Acc, mut f: F) -> Acc
    where
        F: FnMut(Acc, Self::Item) -> Acc,
    {
        let mut acc = init;

        while let Some(value) = self.next() {
            acc = f(acc, value);
        }

        acc
    }
}

#[gpu]
impl<A, B> SpecZip for Zip<A, B>
where
    A: Iterator + TrustedRandomAccessNoCoerce,
    B: Iterator + TrustedRandomAccessNoCoerce,
{
    fn spec_fold<Acc, F>(mut self, init: Acc, mut f: F) -> Acc
    where
        F: FnMut(Acc, Self::Item) -> Acc,
    {
        let mut acc = init;
        let len = self.size_hint().0;

        for i in 0..len {
            // SAFETY: the exact size hint bounds i, and the iterator is discarded afterward.
            // Zip's unchecked-access implementation accounts for its current index.
            let value = unsafe { self.__iterator_get_unchecked(i) };
            acc = f(acc, value);
        }

        acc
    }
}

// Copy `core`'s next_back algorithms so range iteration uses our Step shims rather than UB-check
// machinery already inlined into precompiled `core`.
#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("<core::iter::Zip<A, B> as core::iter::DoubleEndedIterator>::next_back")
)]
pub fn zip_next_back<A, B>(iter: &mut Zip<A, B>) -> Option<(A::Item, B::Item)>
where
    A: DoubleEndedIterator + ExactSizeIterator,
    B: DoubleEndedIterator + ExactSizeIterator,
{
    iter.spec_next_back()
}

#[gpu]
trait SpecZipNextBack: DoubleEndedIterator {
    fn spec_next_back(&mut self) -> Option<Self::Item>;
}

#[gpu]
impl<A, B> SpecZipNextBack for Zip<A, B>
where
    A: DoubleEndedIterator + ExactSizeIterator,
    B: DoubleEndedIterator + ExactSizeIterator,
{
    default fn spec_next_back(&mut self) -> Option<Self::Item> {
        let a_sz = unsafe { intrinsic::zip_a_mut(self) }.len();
        let b_sz = unsafe { intrinsic::zip_b_mut(self) }.len();

        if a_sz > b_sz {
            for _ in 0..a_sz - b_sz {
                unsafe { intrinsic::zip_a_mut(self) }.next_back();
            }
        } else {
            for _ in 0..b_sz - a_sz {
                unsafe { intrinsic::zip_b_mut(self) }.next_back();
            }
        }

        match (
            unsafe { intrinsic::zip_a_mut(self) }.next_back(),
            unsafe { intrinsic::zip_b_mut(self) }.next_back(),
        ) {
            (Some(a), Some(b)) => Some((a, b)),
            // ExactSizeIterator guarantees both sources are exhausted together.
            _ => None,
        }
    }
}

#[gpu]
impl<A, B> SpecZipNextBack for Zip<A, B>
where
    A: DoubleEndedIterator + ExactSizeIterator + TrustedRandomAccess,
    B: DoubleEndedIterator + ExactSizeIterator + TrustedRandomAccess,
{
    fn spec_next_back(&mut self) -> Option<Self::Item> {
        let index = *unsafe { intrinsic::zip_index_mut(self) };
        let old_len = *unsafe { intrinsic::zip_len_mut(self) };

        if index < old_len {
            // Update before invoking user code so no index or tail is visited twice.
            *unsafe { intrinsic::zip_len_mut(self) } -= 1;

            if A::MAY_HAVE_SIDE_EFFECT || B::MAY_HAVE_SIDE_EFFECT {
                let sz_a = unsafe { intrinsic::zip_a_mut(self) }.size();
                let sz_b = unsafe { intrinsic::zip_b_mut(self) }.size();

                // Only the first reverse call may trim the unmatched tails. Forward
                // iteration advances Zip's index, not the underlying iterators.
                if sz_a != sz_b && (old_len == sz_a || old_len == sz_b) {
                    if A::MAY_HAVE_SIDE_EFFECT && sz_a > old_len {
                        for _ in 0..sz_a - old_len {
                            unsafe { intrinsic::zip_a_mut(self) }.next_back();
                        }
                    }

                    if B::MAY_HAVE_SIDE_EFFECT && sz_b > old_len {
                        for _ in 0..sz_b - old_len {
                            unsafe { intrinsic::zip_b_mut(self) }.next_back();
                        }
                    }
                }
            }

            let i = old_len - 1;

            // SAFETY: index <= i < old_len bounds both sources, and decrementing
            // Zip's length ensures this index cannot be returned again.
            unsafe {
                Some((
                    intrinsic::zip_a_mut(self).__iterator_get_unchecked(i),
                    intrinsic::zip_b_mut(self).__iterator_get_unchecked(i),
                ))
            }
        } else {
            None
        }
    }
}
