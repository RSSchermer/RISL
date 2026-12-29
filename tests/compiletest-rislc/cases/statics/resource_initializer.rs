use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[resource(group = 0, binding = 0)]
    static VALUE: Uniform<u32> = unsafe { core::mem::zeroed() };
    //~^ ERROR: a `static` with the `resource` attribute must not provide an initializer expression
}
