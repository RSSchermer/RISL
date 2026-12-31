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
    #[vertex]
    //~^^ ERROR: duplicate `vertex` attribute definition
    fn duplicate_attribute() -> VertexOutput {
        VertexOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }
}
