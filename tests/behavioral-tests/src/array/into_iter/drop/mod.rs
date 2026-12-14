#![cfg(feature = "test_array_into_iter_drop")]

use risl::gpu;

mod advance_back_by;
mod advance_by;
mod count;
mod last;
mod try_fold;

// Scalar-shaped, but its destructor still needs an addressable local.
#[gpu]
struct ItemDirect<'a> {
    drops: &'a mut u32,
}

#[gpu]
impl<'a> ItemDirect<'a> {
    fn new(drops: &'a mut u32) -> Self {
        Self { drops }
    }
}

#[gpu]
impl Drop for ItemDirect<'_> {
    fn drop(&mut self) {
        *self.drops += 1;
    }
}

// The larger aggregate exercises indirect item returns with the same drop effect.
#[gpu]
struct ItemIndirect<'a> {
    drops: &'a mut u32,
    _padding: [u32; 8],
}

#[gpu]
impl<'a> ItemIndirect<'a> {
    fn new(drops: &'a mut u32) -> Self {
        Self {
            drops,
            _padding: [0; 8],
        }
    }
}

#[gpu]
impl Drop for ItemIndirect<'_> {
    fn drop(&mut self) {
        *self.drops += 1;
    }
}
