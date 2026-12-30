#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[shader_io]
    struct InvalidOutput {
        #[location(0)]
        #[blend_src(2)]
        //~^ ERROR: the value of a `blend_src` attribute must be either `0` or `1`
        greater_than_one: vec4_f32,

        #[location(1)]
        #[blend_src(4294967295)]
        //~^ ERROR: the value of a `blend_src` attribute must be either `0` or `1`
        max_u32: vec4_f32,

        #[location(2)]
        #[blend_src()]
        //~^ ERROR: `blend_src` attribute expected one argument
        missing_argument: vec4_f32,

        #[location(3)]
        #[blend_src(0, 1)]
        //~^ ERROR: `blend_src` attribute expected one argument
        multiple_arguments: vec4_f32,
    }

    #[fragment]
    fn invalid_blend_sources() -> InvalidOutput {
        InvalidOutput {
            greater_than_one: vec4_f32(1.0, 0.0, 0.0, 1.0),
            max_u32: vec4_f32(0.0, 1.0, 0.0, 1.0),
            missing_argument: vec4_f32(0.0, 0.0, 1.0, 1.0),
            multiple_arguments: vec4_f32(1.0, 1.0, 1.0, 1.0),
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
