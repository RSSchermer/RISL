#![allow(dead_code)]

use risl::prelude::*;

#[gpu]
#[shader_io]
struct VertexOutput {
    #[builtin(position)]
    position: vec4_f32,
}

#[compute]
fn root_compute() {}
//~^ ERROR: entry-point functions must be declared directly inside a `shader_module` module

#[vertex]
fn root_vertex() -> VertexOutput {
    //~^ ERROR: entry-point functions must be declared directly inside a `shader_module` module
    VertexOutput {
        position: vec4_f32(0.0, 0.0, 0.0, 1.0),
    }
}

#[fragment]
fn root_fragment() {}
//~^ ERROR: entry-point functions must be declared directly inside a `shader_module` module

mod ordinary {
    use super::*;

    #[compute]
    fn ordinary_compute() {}
    //~^ ERROR: entry-point functions must be declared directly inside a `shader_module` module

    #[vertex]
    fn ordinary_vertex() -> VertexOutput {
        //~^ ERROR: entry-point functions must be declared directly inside a `shader_module` module
        VertexOutput {
            position: vec4_f32(0.0, 0.0, 0.0, 1.0),
        }
    }

    #[fragment]
    fn ordinary_fragment() {}
    //~^ ERROR: entry-point functions must be declared directly inside a `shader_module` module

    #[shader_module]
    mod shader {
        use super::*;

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
}

#[shader_module]
mod shader {
    use super::*;

    mod nested {
        use super::*;

        #[compute]
        fn nested_compute() {}
        //~^ ERROR: entry-point functions must be declared directly inside a `shader_module` module

        #[vertex]
        fn nested_vertex() -> VertexOutput {
            //~^ ERROR: entry-point functions must be declared directly inside a `shader_module` module
            VertexOutput {
                position: vec4_f32(0.0, 0.0, 0.0, 1.0),
            }
        }

        #[fragment]
        fn nested_fragment() {}
        //~^ ERROR: entry-point functions must be declared directly inside a `shader_module` module
    }

    fn helper() {
        #[compute]
        fn local_compute() {}
        //~^ ERROR: entry-point functions must be declared directly inside a `shader_module` module

        #[vertex]
        fn local_vertex() -> VertexOutput {
            //~^ ERROR: entry-point functions must be declared directly inside a `shader_module` module
            VertexOutput {
                position: vec4_f32(0.0, 0.0, 0.0, 1.0),
            }
        }

        #[fragment]
        fn local_fragment() {}
        //~^ ERROR: entry-point functions must be declared directly inside a `shader_module` module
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
