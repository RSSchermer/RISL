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

    struct MethodTarget;

    impl MethodTarget {
        #[vertex]
        //~^ ERROR: the `vertex` attribute can only be applied to free functions
        fn associated_vertex() -> VertexOutput {
            VertexOutput {
                position: vec4_f32(0.0, 0.0, 0.0, 1.0),
            }
        }

        #[vertex]
        //~^ ERROR: the `vertex` attribute can only be applied to free functions
        fn vertex_method(&self) -> VertexOutput {
            VertexOutput {
                position: vec4_f32(0.0, 0.0, 0.0, 1.0),
            }
        }
    }

    trait TraitMethods {
        #[vertex]
        //~^ ERROR: the `vertex` attribute can only be applied to free functions
        fn trait_vertex(&self) -> VertexOutput {
            VertexOutput {
                position: vec4_f32(0.0, 0.0, 0.0, 1.0),
            }
        }
    }

    impl TraitMethods for MethodTarget {
        #[vertex]
        //~^ ERROR: the `vertex` attribute can only be applied to free functions
        fn trait_vertex(&self) -> VertexOutput {
            VertexOutput {
                position: vec4_f32(0.0, 0.0, 0.0, 1.0),
            }
        }
    }
}
