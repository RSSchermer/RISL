#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[compute]
    #[workgroup_size(x = 8)]
    #[workgroup_size(x = 8)]
    //~^^ ERROR: duplicate `workgroup_size` attribute definition
    fn identical_dimensions() {}

    #[compute]
    #[workgroup_size(x = 8)]
    #[workgroup_size(x = 4, y = 2)]
    //~^^ ERROR: duplicate `workgroup_size` attribute definition
    fn different_dimensions() {}
}
