#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[resource(group = 0, binding = 0)]
    fn invalid_function() {}
    //~^ ERROR: expected `static`

    #[resource(group = 0, binding = 0)]
    struct InvalidStruct {
        //~^ ERROR: expected `static`
        value: u32,
    }

    #[resource(group = 0, binding = 0)]
    enum InvalidEnum {
        //~^ ERROR: expected `static`
        Value,
    }

    #[resource(group = 0, binding = 0)]
    union InvalidUnion {
        //~^ ERROR: expected `static`
        value: u32,
    }

    #[resource(group = 0, binding = 0)]
    mod invalid_module {}
    //~^ ERROR: expected `static`

    #[resource(group = 0, binding = 0)]
    const INVALID_CONST: u32 = 0;
    //~^ ERROR: expected `static`

    #[resource(group = 0, binding = 0)]
    type InvalidAlias = u32;
    //~^ ERROR: expected `static`

    #[resource(group = 0, binding = 0)]
    trait InvalidTrait {}
    //~^ ERROR: expected `static`

    struct ImplTarget;

    #[resource(group = 0, binding = 0)]
    impl ImplTarget {}
    //~^ ERROR: expected `static`

    #[resource(group = 0, binding = 0)]
    static VALID_RESOURCE: Uniform<u32>;
}
