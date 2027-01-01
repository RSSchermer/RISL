#![allow(dead_code)]

use risl::prelude::*;

// RISL disables runtime overflow check panics, but this should not affect compile time lints for
// operations that would otherwise panic at runtime.

// Use a public shader module so its function bodies reach MIR linting.
#[shader_module]
pub mod shader {
    fn addition_overflow() -> u32 {
        u32::MAX + 1
        //~^ ERROR: this arithmetic operation will overflow
    }

    fn negation_overflow() -> i32 {
        -i32::MIN
        //~^ ERROR: this arithmetic operation will overflow
    }

    fn shift_overflow() -> u32 {
        1 << 32
        //~^ ERROR: this arithmetic operation will overflow
    }
}
