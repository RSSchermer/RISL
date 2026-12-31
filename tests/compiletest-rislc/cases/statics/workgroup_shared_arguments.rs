#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[workgroup_shared(0)]
    //~^ ERROR: the `workgroup_shared` attribute does not accept any arguments
    static LITERAL_ARGUMENT: Workgroup<u32>;

    #[workgroup_shared(size = 4)]
    //~^ ERROR: the `workgroup_shared` attribute does not accept any arguments
    static NAMED_ARGUMENT: Workgroup<u32>;

    #[workgroup_shared]
    static VALID_WORKGROUP: Workgroup<u32>;
}
