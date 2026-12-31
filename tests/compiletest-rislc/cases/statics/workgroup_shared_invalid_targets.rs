#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[workgroup_shared]
    fn invalid_function() {}
    //~^ ERROR: expected `static`

    #[workgroup_shared]
    struct InvalidStruct {
        //~^ ERROR: expected `static`
        value: u32,
    }

    #[workgroup_shared]
    enum InvalidEnum {
        //~^ ERROR: expected `static`
        Value,
    }

    #[workgroup_shared]
    union InvalidUnion {
        //~^ ERROR: expected `static`
        value: u32,
    }

    #[workgroup_shared]
    mod invalid_module {}
    //~^ ERROR: expected `static`

    #[workgroup_shared]
    const INVALID_CONST: u32 = 0;
    //~^ ERROR: expected `static`

    #[workgroup_shared]
    type InvalidAlias = u32;
    //~^ ERROR: expected `static`

    #[workgroup_shared]
    trait InvalidTrait {}
    //~^ ERROR: expected `static`

    struct ImplTarget;

    #[workgroup_shared]
    impl ImplTarget {}
    //~^ ERROR: expected `static`

    #[workgroup_shared]
    static VALID_WORKGROUP: Workgroup<u32>;
}
