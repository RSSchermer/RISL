#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[workgroup_size(x = 8)]
    //~^ ERROR: the `workgroup_size` attribute can only be used on `compute` entry-points
    fn ordinary() {}

    #[vertex]
    #[workgroup_size(x = 8)]
    //~^ ERROR: the `workgroup_size` attribute can only be used on `compute` entry-points
    fn vertex_main() {}

    #[fragment]
    #[workgroup_size(x = 8)]
    //~^ ERROR: the `workgroup_size` attribute can only be used on `compute` entry-points
    fn fragment_main() {}

    #[compute]
    #[workgroup_size(x = 8)]
    fn compute_main() {}
}
