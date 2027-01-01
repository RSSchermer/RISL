#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    static DIRECT: u32 = 1;
    //~^ ERROR: statics inside shader modules must have a `resource` or `workgroup_shared` attribute

    mod ordinary {
        static NESTED: u32 = 1;
        //~^ ERROR: statics inside shader modules must have a `resource` or `workgroup_shared` attribute

        mod deeper {
            static DEEPER: u32 = 1;
            //~^ ERROR: statics inside shader modules must have a `resource` or `workgroup_shared` attribute
        }
    }

    fn helper() {
        static LOCAL: u32 = 1;
        //~^ ERROR: statics inside shader modules must have a `resource` or `workgroup_shared` attribute

        mod local_module {
            static LOCAL_MODULE: u32 = 1;
            //~^ ERROR: statics inside shader modules must have a `resource` or `workgroup_shared` attribute
        }
    }
}

static RUST_STATIC: u32 = 1;

mod ordinary {
    static RUST_STATIC: u32 = 1;

    fn helper() {
        static LOCAL: u32 = 1;
    }
}

fn helper() {
    static LOCAL: u32 = 1;

    mod local_module {
        static LOCAL_MODULE: u32 = 1;
    }
}
