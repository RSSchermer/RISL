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

    #[vertex(1)]
    //~^ ERROR: the `vertex` attribute does not accept any arguments
    fn unnamed_argument() -> VertexOutput {
        VertexOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }

    #[vertex(value = 1)]
    //~^ ERROR: the `vertex` attribute does not accept any arguments
    fn named_argument() -> VertexOutput {
        VertexOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }

    #[vertex]
    //~^ ERROR: the `vertex` attribute can only be applied to functions
    struct InvalidStruct {
        value: u32,
    }

    #[vertex]
    //~^ ERROR: the `vertex` attribute can only be applied to functions
    enum InvalidEnum {
        Value,
    }

    #[vertex]
    //~^ ERROR: the `vertex` attribute can only be applied to functions
    union InvalidUnion {
        value: u32,
    }

    #[vertex]
    //~^ ERROR: the `vertex` attribute can only be applied to functions
    mod invalid_module {}

    #[vertex]
    //~^ ERROR: the `vertex` attribute can only be applied to functions
    const INVALID_CONST: u32 = 0;

    #[vertex]
    //~^ ERROR: the `vertex` attribute can only be applied to functions
    static INVALID_STATIC: u32 = 0;

    #[vertex]
    //~^ ERROR: the `vertex` attribute can only be applied to functions
    type InvalidAlias = u32;

    #[vertex]
    //~^ ERROR: the `vertex` attribute can only be applied to functions
    trait InvalidTrait {}

    struct ImplTarget;

    #[vertex]
    //~^ ERROR: the `vertex` attribute can only be applied to functions
    impl ImplTarget {}

    #[vertex]
    fn valid_entry_point() -> VertexOutput {
        VertexOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }
}
