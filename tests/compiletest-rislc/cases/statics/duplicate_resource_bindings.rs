#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use super::*;

    #[resource(group = 0, binding = 0)]
    static FIRST: Uniform<u32>;

    #[resource(group = 0, binding = 0)]
    //~^ ERROR: resource binding (group = 0, binding = 0) is already used in this shader module
    static DUPLICATE: Uniform<u32>;

    #[resource(group = 0, binding = 0)]
    //~^ ERROR: resource binding (group = 0, binding = 0) is already used in this shader module
    static THIRD: Uniform<u32>;

    #[resource(group = 2, binding = 3)]
    static STORAGE: Storage<u32>;

    #[resource(binding = 3, group = 2)]
    //~^ ERROR: resource binding (group = 2, binding = 3) is already used in this shader module
    static STORAGE_MUT: StorageMut<u32>;

    #[resource(group = 2, binding = 3)]
    //~^ ERROR: resource binding (group = 2, binding = 3) is already used in this shader module
    static UNIFORM: Uniform<u32>;

    #[resource(group = 0, binding = 1)]
    static DIFFERENT_BINDING: Uniform<u32>;

    #[resource(group = 1, binding = 0)]
    static DIFFERENT_GROUP: Storage<u32>;
}

#[shader_module]
mod other_shader {
    use super::*;

    #[resource(group = 0, binding = 0)]
    static REUSED: StorageMut<u32>;

    #[resource(group = 2, binding = 3)]
    static ALSO_REUSED: Uniform<u32>;
}
