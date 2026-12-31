#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[fragment]
    fn invalid_inputs(
        #[location(0)]
        #[blend_src(0)]
        //~^ ERROR: the `blend_src` attribute is only valid on struct fields
        source_0: vec4_f32,
        #[location(0)]
        #[blend_src(1)]
        //~^ ERROR: the `blend_src` attribute is only valid on struct fields
        source_1: vec4_f32,
    ) {
    }
}
