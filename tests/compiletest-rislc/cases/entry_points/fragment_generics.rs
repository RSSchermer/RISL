#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[fragment]
    fn lifetime<'a>() {}
    //~^ ERROR: entry-point functions must not have generic parameters

    #[fragment]
    fn type_parameter<T>() {}
    //~^ ERROR: entry-point functions must not have generic parameters

    #[fragment]
    fn const_parameter<const N: u32>() {}
    //~^ ERROR: entry-point functions must not have generic parameters

    // Non entry-point functions can have generics
    fn generic_helper<'a, T, const N: u32>(value: &'a T) -> &'a T {
        value
    }
}
