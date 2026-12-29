// `workgroup_shared` statics are only allowed inside shader modules

mod ordinary {
    use risl::prelude::*;

    #[workgroup_shared]
    //~^ ERROR: the `workgroup_shared` attribute is only supported inside a shader module when compiling with rustc
    static SHARED: Workgroup<u32>;
}

fn main() {}
