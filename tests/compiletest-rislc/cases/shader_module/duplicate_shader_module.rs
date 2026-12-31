#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
#[shader_module]
//~^^ ERROR: duplicate `shader_module` attribute definition
pub mod duplicate_module {}
