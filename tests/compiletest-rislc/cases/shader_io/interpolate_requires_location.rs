#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[fragment]
    fn interpolate_without_binding(
        #[interpolate(perspective)] value: f32,
        //~^ ERROR: the `interpolate` attribute requires the presence of a `location` attribute
    ) {
    }

    #[fragment]
    fn interpolate_with_builtin(
        #[interpolate(perspective)]
        #[builtin(position)]
        value: vec4_f32,
        //~^ ERROR: the `interpolate` attribute requires the presence of a `location` attribute
    ) {
    }

    #[shader_io]
    struct InvalidInput {
        #[interpolate(perspective)]
        without_binding: f32,
        //~^ ERROR: the `interpolate` attribute requires the presence of a `location` attribute
        #[interpolate(perspective)]
        #[builtin(position)]
        with_builtin: vec4_f32,
        //~^ ERROR: the `interpolate` attribute requires the presence of a `location` attribute
    }

    #[fragment]
    fn invalid_struct_binding(input: InvalidInput) {}

    #[fragment]
    fn valid_interpolated_argument(
        #[location(0)]
        #[interpolate(perspective)]
        value: f32,
    ) {
    }

    #[shader_io]
    struct ValidInput {
        #[interpolate(perspective)]
        #[location(0)]
        value: f32,
    }

    #[fragment]
    fn valid_interpolated_struct(input: ValidInput) {}
}
