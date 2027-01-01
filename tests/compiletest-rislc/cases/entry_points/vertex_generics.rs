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
    fn lifetime<'a>() -> VertexOutput {
        //~^ ERROR: entry-point functions must not have generic parameters
        VertexOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }

    #[vertex]
    fn type_parameter<T>() -> VertexOutput {
        //~^ ERROR: entry-point functions must not have generic parameters
        VertexOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }

    #[vertex]
    fn const_parameter<const N: u32>() -> VertexOutput {
        //~^ ERROR: entry-point functions must not have generic parameters
        VertexOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }
    
    // Non entry-point functions can have generics
    fn generic_helper<'a, T, const N: u32>(value: &'a T) -> &'a T {
        value
    }
}
