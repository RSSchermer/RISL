#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[workgroup_size(x = 8)]
    //~^ ERROR: the `workgroup_size` attribute can only be applied to functions
    struct InvalidStruct {
        value: u32,
    }

    #[workgroup_size(x = 8)]
    //~^ ERROR: the `workgroup_size` attribute can only be applied to functions
    enum InvalidEnum {
        Value,
    }

    #[workgroup_size(x = 8)]
    //~^ ERROR: the `workgroup_size` attribute can only be applied to functions
    union InvalidUnion {
        value: u32,
    }

    #[workgroup_size(x = 8)]
    //~^ ERROR: the `workgroup_size` attribute can only be applied to functions
    mod invalid_module {}

    #[workgroup_size(x = 8)]
    //~^ ERROR: the `workgroup_size` attribute can only be applied to functions
    const INVALID_CONST: u32 = 0;

    #[workgroup_size(x = 8)]
    //~^ ERROR: the `workgroup_size` attribute can only be applied to functions
    static INVALID_STATIC: u32 = 0;

    #[workgroup_size(x = 8)]
    //~^ ERROR: the `workgroup_size` attribute can only be applied to functions
    type InvalidAlias = u32;

    #[workgroup_size(x = 8)]
    //~^ ERROR: the `workgroup_size` attribute can only be applied to functions
    trait InvalidTrait {}

    struct ImplTarget;

    #[workgroup_size(x = 8)]
    //~^ ERROR: the `workgroup_size` attribute can only be applied to functions
    impl ImplTarget {}

    #[compute]
    #[workgroup_size(x = 8)]
    fn valid_entry_point() {}
}
