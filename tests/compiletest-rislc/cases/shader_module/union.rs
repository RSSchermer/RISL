#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    union Direct {
        //~^ ERROR: shader modules must not contain `union` items
        integer: u32,
        float: f32,
    }

    mod ordinary {
        mod deeper {
            union Nested {
                //~^ ERROR: shader modules must not contain `union` items
                integer: u32,
                float: f32,
            }
        }
    }

    fn helper() {
        union Local {
            //~^ ERROR: shader modules must not contain `union` items
            integer: u32,
            float: f32,
        }
    }
}

union Outside {
    integer: u32,
    float: f32,
}

mod ordinary {
    union Outside {
        integer: u32,
        float: f32,
    }
}

fn helper() {
    union Outside {
        integer: u32,
        float: f32,
    }
}
