#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[resource]
    //~^ ERROR: the `resource` attribute requires a `group` property
    static MISSING_PROPERTIES: Uniform<u32>;

    #[resource(binding = 0)]
    //~^ ERROR: the `resource` attribute requires a `group` property
    static MISSING_GROUP: Uniform<u32>;

    #[resource(group = 0)]
    //~^ ERROR: the `resource` attribute requires a `binding` property
    static MISSING_BINDING: Uniform<u32>;

    #[resource(group = 0, binding = 0, unknown = 0)]
    //~^ ERROR: unsupported property; expected `group` or `binding`
    static UNKNOWN_PROPERTY: Uniform<u32>;

    #[resource(group = index, binding = 0)]
    //~^ ERROR: expected integer literal
    static IDENTIFIER_GROUP: Uniform<u32>;

    #[resource(group = "0", binding = 0)]
    //~^ ERROR: expected integer literal
    static STRING_GROUP: Uniform<u32>;

    #[resource(group = 0, binding = index)]
    //~^ ERROR: expected integer literal
    static IDENTIFIER_BINDING: Uniform<u32>;

    #[resource(group = 0, binding = "0")]
    //~^ ERROR: expected integer literal
    static STRING_BINDING: Uniform<u32>;
}
