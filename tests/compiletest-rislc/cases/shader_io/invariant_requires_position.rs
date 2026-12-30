#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[fragment]
    fn invariant_without_binding(
        #[invariant] value: vec4_f32,
        //~^ ERROR: the `invariant` attribute requires the presence of a `#[builtin(position)]` attribute
    ) {
    }

    #[fragment]
    fn invariant_with_location(
        #[invariant]
        #[location(0)]
        value: f32,
        //~^ ERROR: the `invariant` attribute requires the presence of a `#[builtin(position)]` attribute
    ) {
    }

    #[fragment]
    fn invariant_with_other_builtin(
        #[invariant]
        #[builtin(front_facing)]
        value: bool,
        //~^ ERROR: the `invariant` attribute requires the presence of a `#[builtin(position)]` attribute
    ) {
    }

    #[shader_io]
    struct InvalidInput {
        #[invariant]
        without_binding: vec4_f32,
        //~^ ERROR: the `invariant` attribute requires the presence of a `#[builtin(position)]` attribute
        #[invariant]
        #[location(0)]
        with_location: f32,
        //~^ ERROR: the `invariant` attribute requires the presence of a `#[builtin(position)]` attribute
        #[invariant]
        #[builtin(front_facing)]
        with_other_builtin: bool,
        //~^ ERROR: the `invariant` attribute requires the presence of a `#[builtin(position)]` attribute
    }

    #[fragment]
    fn invalid_struct_binding(input: InvalidInput) {}

    #[shader_io]
    struct VertexOutput {
        #[invariant]
        #[builtin(position)]
        position: vec4_f32,
    }

    #[vertex]
    fn valid_invariant_position() -> VertexOutput {
        VertexOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }
}
