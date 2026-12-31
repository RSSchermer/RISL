#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[fragment(1)]
    //~^ ERROR: the `fragment` attribute does not accept any arguments
    fn unnamed_argument() {}

    #[fragment(value = 1)]
    //~^ ERROR: the `fragment` attribute does not accept any arguments
    fn named_argument() {}

    #[fragment]
    //~^ ERROR: the `fragment` attribute can only be applied to functions
    struct InvalidStruct {
        value: u32,
    }

    #[fragment]
    //~^ ERROR: the `fragment` attribute can only be applied to functions
    enum InvalidEnum {
        Value,
    }

    #[fragment]
    //~^ ERROR: the `fragment` attribute can only be applied to functions
    union InvalidUnion {
        value: u32,
    }

    #[fragment]
    //~^ ERROR: the `fragment` attribute can only be applied to functions
    mod invalid_module {}

    #[fragment]
    //~^ ERROR: the `fragment` attribute can only be applied to functions
    const INVALID_CONST: u32 = 0;

    #[fragment]
    //~^ ERROR: the `fragment` attribute can only be applied to functions
    static INVALID_STATIC: u32 = 0;

    #[fragment]
    //~^ ERROR: the `fragment` attribute can only be applied to functions
    type InvalidAlias = u32;

    #[fragment]
    //~^ ERROR: the `fragment` attribute can only be applied to functions
    trait InvalidTrait {}

    struct ImplTarget;

    #[fragment]
    //~^ ERROR: the `fragment` attribute can only be applied to functions
    impl ImplTarget {}

    #[fragment]
    fn valid_entry_point() {}
}
