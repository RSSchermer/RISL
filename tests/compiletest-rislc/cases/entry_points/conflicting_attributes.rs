#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[gpu]
    #[compute]
    fn gpu_compute() {}
    //~^ ERROR: the `gpu`, `compute`, `vertex` and `fragment` attributes are mutually exclusive

    #[gpu]
    #[vertex]
    fn gpu_vertex() {}
    //~^ ERROR: the `gpu`, `compute`, `vertex` and `fragment` attributes are mutually exclusive

    #[gpu]
    #[fragment]
    fn gpu_fragment() {}
    //~^ ERROR: the `gpu`, `compute`, `vertex` and `fragment` attributes are mutually exclusive

    #[compute]
    #[vertex]
    fn compute_vertex() {}
    //~^ ERROR: the `gpu`, `compute`, `vertex` and `fragment` attributes are mutually exclusive

    #[compute]
    #[fragment]
    fn compute_fragment() {}
    //~^ ERROR: the `gpu`, `compute`, `vertex` and `fragment` attributes are mutually exclusive

    #[vertex]
    #[fragment]
    fn vertex_fragment() {}
    //~^ ERROR: the `gpu`, `compute`, `vertex` and `fragment` attributes are mutually exclusive

    #[gpu]
    fn gpu_only() {}

    #[compute]
    fn compute_only() {}

    #[vertex]
    fn vertex_only() {}

    #[fragment]
    fn fragment_only() {}
}
