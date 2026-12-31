#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    struct MethodTarget;

    impl MethodTarget {
        #[compute]
        //~^ ERROR: the `compute` attribute can only be applied to free functions
        fn associated_compute() {}

        #[compute]
        //~^ ERROR: the `compute` attribute can only be applied to free functions
        fn compute_method(&self) {}
    }

    trait TraitMethods {
        #[compute]
        //~^ ERROR: the `compute` attribute can only be applied to free functions
        fn trait_compute(&self) {}
    }

    impl TraitMethods for MethodTarget {
        #[compute]
        //~^ ERROR: the `compute` attribute can only be applied to free functions
        fn trait_compute(&self) {}
    }
}
