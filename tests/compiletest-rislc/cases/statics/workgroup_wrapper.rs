#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    struct Workgroup<T>(T);

    #[workgroup_shared]
    static SCALAR: u32;
    //~^ ERROR: a workgroup static must have type `Workgroup<T>`

    #[workgroup_shared]
    static RESOURCE: Uniform<u32>;
    //~^ ERROR: a workgroup static must have type `Workgroup<T>`

    #[workgroup_shared]
    static SAME_NAME: Workgroup<u32>;
    //~^ ERROR: a workgroup static must have type `Workgroup<T>`

    #[workgroup_shared]
    static VALID_DIRECT: risl::workgroup::Workgroup<u32>;

    type WorkgroupAlias = risl::workgroup::Workgroup<u32>;

    #[workgroup_shared]
    static VALID_ALIAS: WorkgroupAlias;
}
