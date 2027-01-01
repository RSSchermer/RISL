#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    unsafe extern "C" {
        //~^ ERROR: shader modules must not contain `extern` blocks
        fn direct();
    }

    mod ordinary {
        mod deeper {
            unsafe extern "C" {
                //~^ ERROR: shader modules must not contain `extern` blocks
                fn nested();
            }
        }
    }

    fn helper() {
        unsafe extern "C" {
            //~^ ERROR: shader modules must not contain `extern` blocks
            fn local();
        }
    }

    unsafe extern "C" {}
    //~^ ERROR: shader modules must not contain `extern` blocks
}

unsafe extern "C" {
    fn outside();
}

mod ordinary {
    unsafe extern "C" {
        fn outside_module();
    }
}

fn helper() {
    unsafe extern "C" {
        fn outside_function();
    }
}
