#![allow(dead_code)]

use risl::prelude::*;

#[gpu]
//~^ ERROR: the `gpu` attribute can only be applied to `fn`, `trait`, `impl`, `struct` and `enum` items
union InvalidUnion {
    value: u32,
}

#[gpu]
//~^ ERROR: the `gpu` attribute can only be applied to `fn`, `trait`, `impl`, `struct` and `enum` items
mod invalid_module {}

#[gpu]
//~^ ERROR: the `gpu` attribute can only be applied to `fn`, `trait`, `impl`, `struct` and `enum` items
const INVALID_CONST: u32 = 0;

#[gpu]
//~^ ERROR: the `gpu` attribute can only be applied to `fn`, `trait`, `impl`, `struct` and `enum` items
static INVALID_STATIC: u32 = 0;

#[gpu]
//~^ ERROR: the `gpu` attribute can only be applied to `fn`, `trait`, `impl`, `struct` and `enum` items
type InvalidAlias = u32;

#[gpu]
fn valid_function() {}

#[gpu]
struct ValidStruct {
    value: u32,
}

#[gpu]
enum ValidEnum {
    Value,
}

#[gpu]
trait ValidTrait {
    fn value(&self) -> u32;
}

#[gpu]
impl ValidTrait for ValidStruct {
    fn value(&self) -> u32 {
        self.value
    }
}
