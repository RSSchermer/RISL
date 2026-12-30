#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[fragment]
    fn invalid_location_arguments(
        #[location()]
        //~^ ERROR: `location` attribute expected one argument
        missing_argument: f32,
        #[location(0, 1)]
        //~^ ERROR: `location` attribute expected one argument
        multiple_arguments: f32,
        #[location(index)]
        //~^ ERROR: expected an unsigned 32-bit integer literal
        identifier_argument: f32,
        #[location("0")]
        //~^ ERROR: expected an unsigned 32-bit integer literal
        string_argument: f32,
        #[location(4294967296)]
        //~^ ERROR: expected an unsigned 32-bit integer literal
        overflowing_argument: f32,
    ) {
    }

    #[shader_io]
    struct InvalidInput {
        #[location()]
        //~^ ERROR: `location` attribute expected one argument
        missing_argument: f32,

        #[location(0, 1)]
        //~^ ERROR: `location` attribute expected one argument
        multiple_arguments: f32,

        #[location(index)]
        //~^ ERROR: expected an unsigned 32-bit integer literal
        identifier_argument: f32,

        #[location("0")]
        //~^ ERROR: expected an unsigned 32-bit integer literal
        string_argument: f32,

        #[location(4294967296)]
        //~^ ERROR: expected an unsigned 32-bit integer literal
        overflowing_argument: f32,
    }

    #[fragment]
    fn invalid_location_struct(input: InvalidInput) {}

    #[fragment]
    fn valid_location_arguments(#[location(0)] zero: f32, #[location(1)] nonzero: f32) {}

    #[shader_io]
    struct ValidInput {
        #[location(0)]
        zero: f32,
        #[location(1)]
        nonzero: f32,
    }

    #[fragment]
    fn valid_location_struct(input: ValidInput) {}
}
