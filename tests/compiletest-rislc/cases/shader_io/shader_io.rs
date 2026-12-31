#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[shader_io(1)]
    //~^ ERROR: the `shader_io` attribute does not accept any arguments
    struct UnnamedArgument {
        #[builtin(position)]
        position: vec4_f32,
    }

    #[shader_io(value = 1)]
    //~^ ERROR: the `shader_io` attribute does not accept any arguments
    struct NamedArgument {
        #[builtin(position)]
        position: vec4_f32,
    }

    #[shader_io]
    //~^ ERROR: the `shader_io` attribute can only be applied to `struct` items
    fn invalid_function() {}

    #[shader_io]
    //~^ ERROR: the `shader_io` attribute can only be applied to `struct` items
    enum InvalidEnum {
        Value,
    }

    #[shader_io]
    //~^ ERROR: the `shader_io` attribute can only be applied to `struct` items
    union InvalidUnion {
        value: u32,
    }

    #[shader_io]
    //~^ ERROR: the `shader_io` attribute can only be applied to `struct` items
    mod invalid_module {}

    #[shader_io]
    //~^ ERROR: the `shader_io` attribute can only be applied to `struct` items
    const INVALID_CONST: u32 = 0;

    #[shader_io]
    //~^ ERROR: the `shader_io` attribute can only be applied to `struct` items
    static INVALID_STATIC: u32 = 0;

    #[shader_io]
    //~^ ERROR: the `shader_io` attribute can only be applied to `struct` items
    type InvalidAlias = u32;

    #[shader_io]
    //~^ ERROR: the `shader_io` attribute can only be applied to `struct` items
    trait InvalidTrait {}

    struct ImplTarget;

    #[shader_io]
    //~^ ERROR: the `shader_io` attribute can only be applied to `struct` items
    impl ImplTarget {}

    #[shader_io]
    struct VertexOutput {
        #[builtin(position)]
        position: vec4_f32,
    }

    #[vertex]
    fn valid_entry_point() -> VertexOutput {
        VertexOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }
}
