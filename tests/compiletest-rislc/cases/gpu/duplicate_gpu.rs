#![allow(dead_code)]

use risl::prelude::*;

#[gpu]
#[gpu]
//~^^ ERROR: duplicate `gpu` attribute definition
fn duplicate_function() {}

#[gpu]
#[gpu]
//~^^ ERROR: duplicate `gpu` attribute definition
struct DuplicateStruct {
    value: u32,
}

#[gpu]
#[gpu]
//~^^ ERROR: duplicate `gpu` attribute definition
enum DuplicateEnum {
    Value,
}

#[gpu]
#[gpu]
//~^^ ERROR: duplicate `gpu` attribute definition
trait DuplicateTrait {
    fn value(&self) -> u32;
}

#[gpu]
#[gpu]
//~^^ ERROR: duplicate `gpu` attribute definition
impl DuplicateTrait for DuplicateStruct {
    fn value(&self) -> u32 {
        self.value
    }
}
