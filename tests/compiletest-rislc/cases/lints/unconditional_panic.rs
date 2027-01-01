#![allow(dead_code)]

use risl::prelude::*;

// RISL disables runtime panics for division by zero and zero remainders, but this should not affect
// compile time lints for operations that would otherwise panic at runtime.

// Use a public shader module so its function bodies reach MIR linting.
#[shader_module]
pub mod shader {
    fn division_by_zero() -> u32 {
        1 / 0
        //~^ ERROR: this operation will panic at runtime
    }

    fn remainder_by_zero() -> u32 {
        1 % 0
        //~^ ERROR: this operation will panic at runtime
    }

    fn runtime_dividend_division_by_zero(value: u32) -> u32 {
        value / 0
        //~^ ERROR: this operation will panic at runtime
    }

    fn runtime_dividend_remainder_by_zero(value: u32) -> u32 {
        value % 0
        //~^ ERROR: this operation will panic at runtime
    }
}
