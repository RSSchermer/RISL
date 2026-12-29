// `resource` statics are only allowed inside shader modules

mod ordinary {
    use risl::prelude::*;

    #[resource(group = 0, binding = 0)]
    //~^ ERROR: the `resource` attribute is only supported inside a shader module when compiling with rustc
    static BUFFER: Storage<u32>;
}

fn main() {}
