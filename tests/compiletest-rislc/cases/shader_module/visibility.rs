#![allow(dead_code, unused_imports)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    pub fn public_function() {}
    //~^ ERROR: items directly inside a shader module must be private to that module

    pub(crate) fn crate_function() {}
    //~^ ERROR: items directly inside a shader module must be private to that module

    pub(super) fn parent_function() {}
    //~^ ERROR: items directly inside a shader module must be private to that module

    pub struct PublicStruct;
    //~^ ERROR: items directly inside a shader module must be private to that module

    pub(crate) enum CrateEnum {
        Value,
    }
    //~^^^ ERROR: items directly inside a shader module must be private to that module

    pub(super) trait ParentTrait {}
    //~^ ERROR: items directly inside a shader module must be private to that module

    pub type PublicAlias = u32;
    //~^ ERROR: items directly inside a shader module must be private to that module

    pub(crate) const CRATE_CONSTANT: u32 = 1;
    //~^ ERROR: items directly inside a shader module must be private to that module

    #[resource(group = 0, binding = 0)]
    pub static PUBLIC_RESOURCE: Storage<u32>;
    //~^ ERROR: items directly inside a shader module must be private to that module

    #[workgroup_shared]
    pub(crate) static CRATE_WORKGROUP: Workgroup<u32>;
    //~^ ERROR: items directly inside a shader module must be private to that module

    pub(super) mod parent_module {}
    //~^ ERROR: items directly inside a shader module must be private to that module

    pub use core::ops::Add;
    //~^ ERROR: items directly inside a shader module must be private to that module

    fn private_function() {}
    pub(self) fn self_function() {}
    pub(in crate::shader) fn equivalent_private_function() {}

    struct PrivateStruct {
        pub field: u32,
    }

    impl PrivateStruct {
        pub fn method(&self) {}
    }

    trait PrivateTrait {
        fn method(&self);
    }

    impl PrivateTrait for PrivateStruct {
        fn method(&self) {}
    }

    #[resource(group = 0, binding = 1)]
    pub(self) static PRIVATE_RESOURCE: Uniform<u32>;

    #[workgroup_shared]
    pub(in crate::shader) static PRIVATE_WORKGROUP: Workgroup<u32>;

    pub(self) mod ordinary {
        // Inside a nested module there are now visibility restrictions, since as long as the nested
        // module itself is private to the `shader_module` module, these nested items are also
        // private to the `shader_module` module.

        pub fn public_function() {}
        pub(crate) struct CrateStruct;
        pub(super) const PARENT_CONSTANT: u32 = 1;

        pub mod deeper {
            pub fn public_function() {}
        }
    }

    fn local_items() {
        pub fn local_function() {}
        pub struct LocalStruct;
    }
}

mod outer {
    use risl::prelude::*;

    #[shader_module]
    pub(crate) mod shader {
        pub(in crate::outer) fn ancestor_function() {}
        //~^ ERROR: items directly inside a shader module must be private to that module

        pub(in crate::outer::shader) fn equivalent_private_function() {}
    }
}

mod ordinary {
    pub fn public_function() {}
    pub(crate) struct CrateStruct;
    pub(super) const PARENT_CONSTANT: u32 = 1;
}
