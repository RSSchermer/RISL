#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[compute(1)]
    //~^ ERROR: the `compute` attribute does not accept any arguments
    fn unnamed_argument() {}

    #[compute(x = 8)]
    //~^ ERROR: the `compute` attribute does not accept any arguments
    fn named_argument() {}

    #[compute]
    //~^ ERROR: the `compute` attribute can only be applied to functions
    struct InvalidStruct {
        value: u32,
    }

    #[compute]
    //~^ ERROR: the `compute` attribute can only be applied to functions
    enum InvalidEnum {
        Value,
    }

    #[compute]
    //~^ ERROR: the `compute` attribute can only be applied to functions
    union InvalidUnion {
        value: u32,
    }

    #[compute]
    //~^ ERROR: the `compute` attribute can only be applied to functions
    mod invalid_module {}

    #[compute]
    //~^ ERROR: the `compute` attribute can only be applied to functions
    const INVALID_CONST: u32 = 0;

    #[compute]
    //~^ ERROR: the `compute` attribute can only be applied to functions
    static INVALID_STATIC: u32 = 0;

    #[compute]
    //~^ ERROR: the `compute` attribute can only be applied to functions
    type InvalidAlias = u32;

    #[compute]
    //~^ ERROR: the `compute` attribute can only be applied to functions
    trait InvalidTrait {}

    struct ImplTarget;

    #[compute]
    //~^ ERROR: the `compute` attribute can only be applied to functions
    impl ImplTarget {}

    #[compute]
    fn valid_entry_point() {}
}
