#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[resource(group = 4294967296, binding = 0)]
    //~^ ERROR: expected an unsigned 32-bit integer literal
    static OVERFLOWING_GROUP: Uniform<u32>;

    #[resource(group = 0, binding = 4294967296)]
    //~^ ERROR: expected an unsigned 32-bit integer literal
    static OVERFLOWING_BINDING: Uniform<u32>;

    #[resource(group = 0, binding = 0)]
    static VALID_ZERO: Uniform<u32>;

    #[resource(group = 1, binding = 2)]
    static VALID_NONZERO: Uniform<u32>;

    #[resource(binding = 3, group = 2)]
    static VALID_REVERSED_PROPERTIES: Uniform<u32>;

    #[resource(group = 4294967295, binding = 4294967295)]
    static VALID_MAXIMUM: Uniform<u32>;
}
