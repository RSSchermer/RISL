#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    struct MethodTarget;

    impl MethodTarget {
        #[workgroup_size(x = 8)]
        //~^ ERROR: the `workgroup_size` attribute can only be applied to free functions
        fn associated() {}

        #[workgroup_size(x = 8)]
        //~^ ERROR: the `workgroup_size` attribute can only be applied to free functions
        fn method(&self) {}
    }

    trait TraitMethods {
        #[workgroup_size(x = 8)]
        //~^ ERROR: the `workgroup_size` attribute can only be applied to free functions
        fn trait_method(&self) {}
    }

    impl TraitMethods for MethodTarget {
        #[workgroup_size(x = 8)]
        //~^ ERROR: the `workgroup_size` attribute can only be applied to free functions
        fn trait_method(&self) {}
    }
}
