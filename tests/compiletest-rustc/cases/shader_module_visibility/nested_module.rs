// Shader module items should not be visible outside of shader modules, even when compiling with
// regular rustc.

use risl::prelude::*;

#[shader_module]
mod shader {
    pub mod nested {
        pub fn value() -> u32 {
            1
        }
    }
}

fn main() {
    let _ = shader::nested::value();
    //~^ ERROR: cannot find `nested` in `shader`
}
