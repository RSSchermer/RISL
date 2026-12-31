#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[compute]
    #[workgroup_size(x = 4294967296)]
    //~^ ERROR: expected an unsigned 32-bit integer literal
    fn overflowing_x() {}

    #[compute]
    #[workgroup_size(y = 4294967296)]
    //~^ ERROR: expected an unsigned 32-bit integer literal
    fn overflowing_y() {}

    #[compute]
    #[workgroup_size(z = 4294967296)]
    //~^ ERROR: expected an unsigned 32-bit integer literal
    fn overflowing_z() {}

    #[compute]
    #[workgroup_size(x = 0)]
    //~^ ERROR: the `workgroup_size` dimensions must be greater than zero
    fn zero_x() {}

    #[compute]
    #[workgroup_size(y = 0)]
    //~^ ERROR: the `workgroup_size` dimensions must be greater than zero
    fn zero_y() {}

    #[compute]
    #[workgroup_size(z = 0)]
    //~^ ERROR: the `workgroup_size` dimensions must be greater than zero
    fn zero_z() {}

    #[compute]
    #[workgroup_size(x = 1, y = 1, z = 1)]
    fn minimum_size() {}

    #[compute]
    fn default_size() {}

    #[compute]
    #[workgroup_size()]
    fn empty_size() {}

    #[compute]
    #[workgroup_size(x = 8)]
    fn only_x() {}

    #[compute]
    #[workgroup_size(y = 4)]
    fn only_y() {}

    #[compute]
    #[workgroup_size(z = 2)]
    fn only_z() {}

    #[compute]
    #[workgroup_size(z = 2, x = 8, y = 4)]
    fn reordered_dimensions() {}
}
