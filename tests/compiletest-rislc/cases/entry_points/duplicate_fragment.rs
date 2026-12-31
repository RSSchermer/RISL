#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[fragment]
    #[fragment]
    //~^^ ERROR: duplicate `fragment` attribute definition
    fn duplicate_attribute() {}
}
