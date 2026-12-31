#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[shader_io]
    struct InvalidOutput {
        #[location(0)]
        #[blend_src(0)]
        #[blend_src(0)]
        //~^ ERROR: duplicate `blend_src` attribute definition
        source_0: vec4_f32,
        #[location(0)]
        #[blend_src(1)]
        source_1: vec4_f32,
    }

    #[fragment]
    fn duplicate_blend_src() -> InvalidOutput {
        InvalidOutput {
            source_0: vec4_f32(1.0, 0.0, 0.0, 1.0),
            source_1: vec4_f32(0.0, 1.0, 0.0, 1.0),
        }
    }
}
