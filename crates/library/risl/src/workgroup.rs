pub use risl_macros::workgroup_shared;

use super::{gpu, intrinsic};

#[gpu]
#[cfg_attr(rislc, rislc::mem_resource_ty)]
#[cfg_attr(rislc, rustc_diagnostic_item = "risl_workgroup")]
pub struct Workgroup<T> {
    _init: T,
}

impl<T> Workgroup<T> {
    #[gpu]
    pub unsafe fn as_ref_unchecked(&self) -> &T {
        unsafe { intrinsic::workgroup_as_ref(self) }
    }

    #[gpu]
    pub unsafe fn as_mut_unchecked(&self) -> &mut T {
        unsafe { intrinsic::workgroup_as_mut(self) }
    }
}
