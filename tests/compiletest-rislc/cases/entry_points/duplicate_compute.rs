#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[compute]
    #[compute]
    //~^^ ERROR: duplicate `compute` attribute definition
    fn duplicate_attribute() {}
}
