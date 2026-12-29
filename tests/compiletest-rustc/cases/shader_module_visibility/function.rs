// Shader module items should not be visible outside of shader modules, even when compiling with
// regular rustc.

use risl::prelude::*;

#[shader_module]
mod shader {
    pub fn value() -> u32 {
        1
    }
}

fn main() {
    let _ = shader::value();
    //~^ ERROR: cannot find function `value` in module `shader`
}
