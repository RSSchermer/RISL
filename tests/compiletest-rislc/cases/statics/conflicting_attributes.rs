use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[resource(group = 0, binding = 0)]
    //~^ ERROR: a `static` must not have multiple `resource` or `workgroup_shared` attributes
    #[workgroup_shared]
    static RESOURCE_FIRST: Uniform<u32>;

    #[workgroup_shared]
    //~^ ERROR: a `static` must not have multiple `resource` or `workgroup_shared` attributes
    #[resource(group = 0, binding = 1)]
    static WORKGROUP_FIRST: Workgroup<u32>;

    #[resource(group = 0, binding = 2)]
    //~^ ERROR: a `static` must not have multiple `resource` or `workgroup_shared` attributes
    #[resource(group = 0, binding = 3)]
    static DUPLICATE_RESOURCE: Uniform<u32>;

    #[workgroup_shared]
    //~^ ERROR: a `static` must not have multiple `resource` or `workgroup_shared` attributes
    #[workgroup_shared]
    static DUPLICATE_WORKGROUP: Workgroup<u32>;
}
