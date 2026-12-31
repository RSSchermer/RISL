#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    struct MethodTarget;

    impl MethodTarget {
        #[fragment]
        //~^ ERROR: the `fragment` attribute can only be applied to free functions
        fn associated_fragment() {}

        #[fragment]
        //~^ ERROR: the `fragment` attribute can only be applied to free functions
        fn fragment_method(&self) {}
    }

    trait TraitMethods {
        #[fragment]
        //~^ ERROR: the `fragment` attribute can only be applied to free functions
        fn trait_fragment(&self) {}
    }

    impl TraitMethods for MethodTarget {
        #[fragment]
        //~^ ERROR: the `fragment` attribute can only be applied to free functions
        fn trait_fragment(&self) {}
    }
}
