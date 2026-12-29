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

    #[gpu]
    #[compute]
    fn gpu_compute() {}
    //~^ ERROR: the `gpu`, `compute`, `vertex` and `fragment` attributes are mutually exclusive

    #[gpu]
    #[vertex]
    fn gpu_vertex() -> VertexOutput {
        //~^ ERROR: the `gpu`, `compute`, `vertex` and `fragment` attributes are mutually exclusive
        VertexOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }

    #[gpu]
    #[fragment]
    fn gpu_fragment() {}
    //~^ ERROR: the `gpu`, `compute`, `vertex` and `fragment` attributes are mutually exclusive

    #[compute]
    #[vertex]
    fn compute_vertex() -> VertexOutput {
        //~^ ERROR: the `gpu`, `compute`, `vertex` and `fragment` attributes are mutually exclusive
        VertexOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }

    #[compute]
    #[fragment]
    fn compute_fragment() {}
    //~^ ERROR: the `gpu`, `compute`, `vertex` and `fragment` attributes are mutually exclusive

    #[vertex]
    #[fragment]
    fn vertex_fragment() -> VertexOutput {
        //~^ ERROR: the `gpu`, `compute`, `vertex` and `fragment` attributes are mutually exclusive
        VertexOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }

    #[gpu]
    fn gpu_only() {}

    #[compute]
    fn compute_only() {}

    #[vertex]
    fn vertex_only() -> VertexOutput {
        VertexOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }

    #[fragment]
    fn fragment_only() {}
}
