mod advance_by;
mod all;
mod any;
mod by_ref;
mod cmp;
mod cmp_by;
mod collect;
mod count;
mod eq;
mod eq_by;
mod find;
mod find_map;
mod fold;
mod for_each;
mod ge;
mod gt;
mod is_partitioned;
mod is_sorted;
mod is_sorted_by;
mod is_sorted_by_key;
mod last;
mod le;
mod lt;
mod max;
mod max_by;
mod max_by_key;
mod min;
mod min_by;
mod min_by_key;
mod ne;
mod nth;
mod partial_cmp;
mod partial_cmp_by;
mod partition_in_place;
mod position;
mod product;
mod reduce;
mod rposition;
mod size_hint;
mod sum;
mod try_collect;
mod try_find;
mod try_fold;
mod try_for_each;
mod try_reduce;

use risl::gpu;

#[gpu]
pub struct SimpleIter<const N: usize> {
    pub values: [u32; N],
    pub index: usize,
}

#[gpu]
impl<const N: usize> Iterator for SimpleIter<N> {
    type Item = u32;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= N {
            return None;
        }

        let value = unsafe { *self.values.get_unchecked(self.index) };

        self.index += 1;

        Some(value)
    }
}
