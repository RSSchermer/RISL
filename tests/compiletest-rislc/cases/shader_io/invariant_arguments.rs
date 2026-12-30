#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[fragment]
    fn invariant_literal_argument(
        #[builtin(position)]
        #[invariant(0)]
        //~^ ERROR: `invariant` attribute does not take any arguments
        position: vec4_f32,
    ) {
    }

    #[fragment]
    fn invariant_identifier_argument(
        #[builtin(position)]
        #[invariant(position)]
        //~^ ERROR: `invariant` attribute does not take any arguments
        position: vec4_f32,
    ) {
    }

    #[shader_io]
    struct InvalidLiteralOutput {
        #[builtin(position)]
        #[invariant(0)]
        //~^ ERROR: `invariant` attribute does not take any arguments
        position: vec4_f32,
    }

    #[vertex]
    fn invariant_literal_field() -> InvalidLiteralOutput {
        InvalidLiteralOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }

    #[shader_io]
    struct InvalidIdentifierOutput {
        #[builtin(position)]
        #[invariant(position)]
        //~^ ERROR: `invariant` attribute does not take any arguments
        position: vec4_f32,
    }

    #[vertex]
    fn invariant_identifier_field() -> InvalidIdentifierOutput {
        InvalidIdentifierOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }

    #[shader_io]
    struct VertexOutput {
        #[builtin(position)]
        #[invariant]
        position: vec4_f32,
    }

    #[vertex]
    fn valid_invariant_position() -> VertexOutput {
        VertexOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }
}
