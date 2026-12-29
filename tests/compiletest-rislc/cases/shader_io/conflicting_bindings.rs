#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[shader_io]
    struct VertexOutput {
        #[builtin(position)]
        position: vec4_f32,
    }

    #[vertex]
    fn location_then_builtin(
        #[location(0)]
        #[builtin(vertex_index)]
        value: u32,
        //~^ ERROR: the `location` and `builtin` attributes are mutually exclusive
    ) -> VertexOutput {
        VertexOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }

    #[vertex]
    fn builtin_then_location(
        #[builtin(vertex_index)]
        #[location(0)]
        value: u32,
        //~^ ERROR: the `location` and `builtin` attributes are mutually exclusive
    ) -> VertexOutput {
        VertexOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }

    #[shader_io]
    struct ConflictingInput {
        #[location(0)]
        #[builtin(vertex_index)]
        location_then_builtin: u32,
        //~^ ERROR: the `location` and `builtin` attributes are mutually exclusive
        #[builtin(vertex_index)]
        #[location(1)]
        builtin_then_location: u32,
        //~^ ERROR: the `location` and `builtin` attributes are mutually exclusive
    }

    #[vertex]
    fn duplicate_location(
        #[location(0)]
        #[location(1)]
        //~^ ERROR: duplicate `location` attribute definition
        value: u32,
    ) -> VertexOutput {
        VertexOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }

    #[vertex]
    fn duplicate_builtin(
        #[builtin(vertex_index)]
        #[builtin(instance_index)]
        //~^ ERROR: duplicate `builtin` attribute definition
        value: u32,
    ) -> VertexOutput {
        VertexOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }

    #[shader_io]
    struct DuplicateLocation {
        #[location(0)]
        #[location(1)]
        //~^ ERROR: duplicate `location` attribute definition
        value: u32,
    }

    #[shader_io]
    struct DuplicateBuiltin {
        #[builtin(vertex_index)]
        #[builtin(instance_index)]
        //~^ ERROR: duplicate `builtin` attribute definition
        index: u32,
    }

    #[vertex]
    fn valid_argument_bindings(
        #[location(0)] value: u32,
        #[builtin(vertex_index)] index: u32,
    ) -> VertexOutput {
        VertexOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }

    #[shader_io]
    struct ValidShaderIO {
        #[location(0)]
        value: u32,

        #[builtin(vertex_index)]
        index: u32,
    }

    #[vertex]
    fn valid_struct_bindings(input: ValidShaderIO) -> VertexOutput {
        VertexOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }
}
