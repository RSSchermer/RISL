#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    struct Uniform<T>(T);

    #[resource(group = 0, binding = 0)]
    static SCALAR: u32;
    //~^ ERROR: a resource static must have type `Uniform<T>`, `Storage<T>`, or `StorageMut<T>`

    #[resource(group = 0, binding = 1)]
    static WORKGROUP: Workgroup<u32>;
    //~^ ERROR: a resource static must have type `Uniform<T>`, `Storage<T>`, or `StorageMut<T>`

    #[resource(group = 0, binding = 2)]
    static SAME_NAME: Uniform<u32>;
    //~^ ERROR: a resource static must have type `Uniform<T>`, `Storage<T>`, or `StorageMut<T>`

    #[resource(group = 0, binding = 3)]
    static VALID_UNIFORM: risl::resource::Uniform<u32>;

    #[resource(group = 0, binding = 4)]
    static VALID_STORAGE: Storage<[u32]>;

    #[resource(group = 0, binding = 5)]
    static VALID_STORAGE_MUT: StorageMut<[u32]>;

    type UniformAlias = risl::resource::Uniform<u32>;

    #[resource(group = 0, binding = 6)]
    static VALID_ALIAS: UniformAlias;
}
