#![allow(dead_code)]

use risl::prelude::*;

#[resource(group = 0, binding = 0)]
static ROOT: Uniform<u32>;
//~^ ERROR: resource statics must be declared directly inside a `shader_module` module

mod ordinary {
    use super::*;

    #[resource(group = 0, binding = 1)]
    static ORDINARY: Storage<u32>;
    //~^ ERROR: resource statics must be declared directly inside a `shader_module` module

    #[shader_module]
    mod shader {
        use super::*;

        #[resource(group = 0, binding = 2)]
        static VALID: Uniform<u32>;
    }

    static RUST_STATIC: u32 = 1;
}

fn outside_helper() {
    #[resource(group = 0, binding = 3)]
    static LOCAL: StorageMut<u32>;
    //~^ ERROR: resource statics must be declared directly inside a `shader_module` module

    static RUST_STATIC: u32 = 1;
}

#[shader_module]
mod shader {
    use super::*;

    mod nested {
        use super::*;

        #[resource(group = 0, binding = 4)]
        static NESTED: StorageMut<u32>;
        //~^ ERROR: resource statics must be declared directly inside a `shader_module` module

        mod deeper {
            use super::*;

            #[resource(group = 0, binding = 5)]
            static DEEPER: Storage<u32>;
            //~^ ERROR: resource statics must be declared directly inside a `shader_module` module
        }
    }

    fn helper() {
        #[resource(group = 0, binding = 6)]
        static LOCAL: Uniform<u32>;
        //~^ ERROR: resource statics must be declared directly inside a `shader_module` module

        mod local_module {
            use super::*;

            #[resource(group = 0, binding = 7)]
            static LOCAL_MODULE: Storage<u32>;
            //~^ ERROR: resource statics must be declared directly inside a `shader_module` module
        }
    }

    #[resource(group = 0, binding = 8)]
    static VALID_UNIFORM: Uniform<u32>;

    #[resource(group = 0, binding = 9)]
    static VALID_STORAGE: Storage<u32>;

    #[resource(group = 0, binding = 10)]
    static VALID_STORAGE_MUT: StorageMut<u32>;
}

static RUST_STATIC: u32 = 1;
