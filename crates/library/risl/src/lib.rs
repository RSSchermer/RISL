#![feature(
    core_intrinsics,
    custom_inner_attributes,
    iter_advance_by,
    new_range_api,
    nonzero_internals,
    ptr_metadata,
    specialization,
    step_trait,
    trusted_random_access,
    try_trait_v2
)]
#![cfg_attr(rislc, feature(rustc_attrs))]
#![cfg_attr(rislc, rislc::core_shim_crate)]
extern crate core;

pub mod matrix;
pub mod mem;
pub mod num;
pub mod resource;
pub mod smi;
pub mod vector;
pub mod workgroup;

#[doc(hidden)]
pub mod core_shim;

#[doc(hidden)]
pub mod intrinsic;

pub use risl_macros::gpu;

pub mod prelude {
    pub use super::gpu;
    pub use super::matrix::*;
    pub use super::mem::{Storage, StorageMut, Uniform, Workgroup};
    pub use super::num::F32Ext;
    pub use super::resource::{Resource, resource};
    pub use super::shader::{compute, fragment, shader_io, shader_module, vertex, workgroup_size};
    pub use super::vector::*;
    pub use super::workgroup::workgroup_shared;
}

pub mod shader {
    pub use risl_macros::{
        compute, fragment, shader_io, shader_module, shader_module_interface, shader_wgsl, vertex,
        workgroup_size,
    };
}
