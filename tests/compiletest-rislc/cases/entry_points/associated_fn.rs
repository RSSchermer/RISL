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
        #[compute]
        //~^ ERROR: the `compute` attribute can only be applied to free functions
        fn associated_compute() {}

        #[vertex]
        //~^ ERROR: the `vertex` attribute can only be applied to free functions
        fn associated_vertex() -> VertexOutput {
            VertexOutput {
                position: vec4_f32(0.0, 0.0, 0.0, 1.0),
            }
        }

        #[fragment]
        //~^ ERROR: the `fragment` attribute can only be applied to free functions
        fn associated_fragment() {}

        #[compute]
        //~^ ERROR: the `compute` attribute can only be applied to free functions
        fn compute_method(&self) {}

        #[vertex]
        //~^ ERROR: the `vertex` attribute can only be applied to free functions
        fn vertex_method(&self) -> VertexOutput {
            VertexOutput {
                position: vec4_f32(0.0, 0.0, 0.0, 1.0),
            }
        }

        #[fragment]
        //~^ ERROR: the `fragment` attribute can only be applied to free functions
        fn fragment_method(&self) {}
    }

    trait TraitMethods {
        #[compute]
        //~^ ERROR: the `compute` attribute can only be applied to free functions
        fn trait_compute(&self) {}

        #[vertex]
        //~^ ERROR: the `vertex` attribute can only be applied to free functions
        fn trait_vertex(&self) -> VertexOutput {
            VertexOutput {
                position: vec4_f32(0.0, 0.0, 0.0, 1.0),
            }
        }

        #[fragment]
        //~^ ERROR: the `fragment` attribute can only be applied to free functions
        fn trait_fragment(&self) {}
    }

    impl TraitMethods for MethodTarget {
        #[compute]
        //~^ ERROR: the `compute` attribute can only be applied to free functions
        fn trait_compute(&self) {}

        #[vertex]
        //~^ ERROR: the `vertex` attribute can only be applied to free functions
        fn trait_vertex(&self) -> VertexOutput {
            VertexOutput {
                position: vec4_f32(0.0, 0.0, 0.0, 1.0),
            }
        }

        #[fragment]
        //~^ ERROR: the `fragment` attribute can only be applied to free functions
        fn trait_fragment(&self) {}
    }

    #[compute]
    fn valid_compute() {}

    #[vertex]
    fn valid_vertex() -> VertexOutput {
        VertexOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }

    #[fragment]
    fn valid_fragment() {}
}
