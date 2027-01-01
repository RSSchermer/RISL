#![allow(dead_code)]

use risl::prelude::*;

#[workgroup_shared]
static ROOT: Workgroup<u32>;
//~^ ERROR: workgroup-shared statics must be declared directly inside a `shader_module` module

mod ordinary {
    use super::*;

    #[workgroup_shared]
    static ORDINARY: Workgroup<u32>;
    //~^ ERROR: workgroup-shared statics must be declared directly inside a `shader_module` module

    #[shader_module]
    mod shader {
        use super::*;

        #[workgroup_shared]
        static VALID: Workgroup<u32>;
    }

    static RUST_STATIC: u32 = 1;
}

fn outside_helper() {
    #[workgroup_shared]
    static LOCAL: Workgroup<u32>;
    //~^ ERROR: workgroup-shared statics must be declared directly inside a `shader_module` module

    static RUST_STATIC: u32 = 1;
}

#[shader_module]
mod shader {
    use super::*;

    mod nested {
        use super::*;

        #[workgroup_shared]
        static NESTED: Workgroup<u32>;
        //~^ ERROR: workgroup-shared statics must be declared directly inside a `shader_module` module

        mod deeper {
            use super::*;

            #[workgroup_shared]
            static DEEPER: Workgroup<u32>;
            //~^ ERROR: workgroup-shared statics must be declared directly inside a `shader_module` module
        }
    }

    fn helper() {
        #[workgroup_shared]
        static LOCAL: Workgroup<u32>;
        //~^ ERROR: workgroup-shared statics must be declared directly inside a `shader_module` module

        mod local_module {
            use super::*;

            #[workgroup_shared]
            static LOCAL_MODULE: Workgroup<u32>;
            //~^ ERROR: workgroup-shared statics must be declared directly inside a `shader_module` module
        }
    }

    #[workgroup_shared]
    static VALID: Workgroup<u32>;
}

static RUST_STATIC: u32 = 1;
