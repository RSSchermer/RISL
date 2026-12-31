#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[shader_io]
    struct InvalidOutput {
        #[builtin(position)]
        #[invariant]
        #[invariant]
        //~^ ERROR: duplicate `invariant` attribute definition
        position: vec4_f32,
    }

    #[vertex]
    fn duplicate_invariant() -> InvalidOutput {
        InvalidOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }
}
