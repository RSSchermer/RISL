#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
//~^ ERROR: the `shader_module` attribute can only be applied to `mod` items
fn invalid_function() {}

#[shader_module]
//~^ ERROR: the `shader_module` attribute can only be applied to `mod` items
struct InvalidStruct {
    value: u32,
}

#[shader_module]
//~^ ERROR: the `shader_module` attribute can only be applied to `mod` items
const INVALID_CONST: u32 = 0;

#[shader_module]
//~^ ERROR: the `shader_module` attribute can only be applied to `mod` items
static INVALID_STATIC: u32 = 0;

#[shader_module]
//~^ ERROR: the `shader_module` attribute can only be applied to `mod` items
type InvalidAlias = u32;

#[shader_module]
//~^ ERROR: the `shader_module` attribute can only be applied to `mod` items
trait InvalidTrait {}

struct ImplTarget;

#[shader_module]
//~^ ERROR: the `shader_module` attribute can only be applied to `mod` items
impl ImplTarget {}

#[shader_module]
pub mod valid_module {}
