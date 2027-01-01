#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod outer {
    use risl::prelude::*;

    #[shader_module]
    mod direct {}
    //~^ ERROR: shader modules must not be nested inside other shader modules

    mod ordinary {
        mod deeper {
            use risl::prelude::*;

            #[shader_module]
            mod indirect {}
            //~^ ERROR: shader modules must not be nested inside other shader modules
        }
    }

    fn helper() {
        #[shader_module]
        mod local {}
        //~^ ERROR: shader modules must not be nested inside other shader modules
    }

    mod valid_ordinary {
        mod deeper {}
    }
}

#[shader_module]
mod sibling {}

mod ordinary {
    use risl::prelude::*;

    #[shader_module]
    mod valid_shader {
        mod ordinary {
            mod deeper {}
        }
    }

    #[shader_module]
    mod valid_sibling {}
}
