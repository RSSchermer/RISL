#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[compute]
    #[workgroup_size(w = 4)]
    //~^ ERROR: unsupported property; expected `x`, `y`, or `z`
    fn unknown_dimension() {}

    #[compute]
    #[workgroup_size(4)]
    //~^ ERROR: unexpected literal in nested attribute, expected ident
    fn positional_argument() {}

    #[compute]
    #[workgroup_size(x = size)]
    //~^ ERROR: expected integer literal
    fn identifier_dimension() {}

    #[compute]
    #[workgroup_size(y = "4")]
    //~^ ERROR: expected integer literal
    fn string_dimension() {}

    #[compute]
    #[workgroup_size(z = -1)]
    //~^ ERROR: expected an unsigned integer literal
    fn negative_dimension() {}
}
