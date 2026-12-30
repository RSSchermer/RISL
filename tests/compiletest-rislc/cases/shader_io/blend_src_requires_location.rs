#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[shader_io]
    struct InvalidOutput {
        #[blend_src(0)]
        without_binding: f32,
        //~^ ERROR: the `blend_src` attribute requires the presence of a `location` attribute
        #[blend_src(0)]
        #[builtin(frag_depth)]
        with_builtin: f32,
        //~^ ERROR: the `blend_src` attribute requires the presence of a `location` attribute
    }

    #[fragment]
    fn invalid_struct_binding() -> InvalidOutput {
        InvalidOutput {
            without_binding: 0.0,
            with_builtin: 0.0,
        }
    }

    #[shader_io]
    struct ValidOutput {
        #[location(0)]
        #[blend_src(0)]
        source_0: vec4_f32,
        #[blend_src(1)]
        #[location(0)]
        source_1: vec4_f32,
    }

    #[fragment]
    fn valid_blend_sources() -> ValidOutput {
        ValidOutput {
            source_0: vec4_f32(1.0, 0.0, 0.0, 1.0),
            source_1: vec4_f32(0.0, 1.0, 0.0, 1.0),
        }
    }
}
