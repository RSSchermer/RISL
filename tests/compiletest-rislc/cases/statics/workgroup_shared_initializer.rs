use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[workgroup_shared]
    static VALUE: Workgroup<u32> = unsafe { core::mem::zeroed() };
    //~^ ERROR: a `static` with the `workgroup_shared` attribute must not provide an initializer expression
}
