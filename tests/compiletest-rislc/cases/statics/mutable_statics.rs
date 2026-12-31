#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[resource(group = 0, binding = 0)]
    static mut DATA: StorageMut<u32>;
    //~^ ERROR: a `static` with the `resource` attribute must be immutable

    #[resource(group = 0, binding = 1)]
    static mut UNIFORM: Uniform<u32>;
    //~^ ERROR: a `static` with the `resource` attribute must be immutable

    #[resource(group = 0, binding = 2)]
    static mut STORAGE: Storage<u32>;
    //~^ ERROR: a `static` with the `resource` attribute must be immutable

    #[workgroup_shared]
    static mut SHARED: Workgroup<u32>;
    //~^ ERROR: a `static` with the `workgroup_shared` attribute must be immutable

    #[resource(group = 0, binding = 3)]
    static VALID_RESOURCE: StorageMut<u32>;

    #[resource(group = 0, binding = 4)]
    static VALID_UNIFORM: Uniform<u32>;

    #[resource(group = 0, binding = 5)]
    static VALID_STORAGE: Storage<u32>;

    #[workgroup_shared]
    static VALID_WORKGROUP: Workgroup<u32>;
}
