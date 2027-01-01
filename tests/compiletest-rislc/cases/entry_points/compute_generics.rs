#![allow(dead_code)]

use risl::prelude::*;

#[gpu]
fn generic_helper<'a, T, const N: u32>(value: &'a T) -> &'a T {
    value
}

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[compute]
    fn lifetime<'a>() {}
    //~^ ERROR: entry-point functions must not have generic parameters

    #[compute]
    fn type_parameter<T>() {}
    //~^ ERROR: entry-point functions must not have generic parameters

    #[compute]
    fn const_parameter<const N: u32>() {}
    //~^ ERROR: entry-point functions must not have generic parameters

    // Non entry-point functions can have generics
    fn generic_helper<'a, T, const N: u32>(value: &'a T) -> &'a T {
        value
    }
}
