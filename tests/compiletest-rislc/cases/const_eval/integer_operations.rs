// Keep diagnostic ordering stable during constant evaluation.
//@ compile-flags: -Zthreads=1

#![allow(dead_code, arithmetic_overflow, unconditional_panic)]

use risl::prelude::*;

// RISL disables runtime panics for basic arithmetic and shift operations, but constant evaluation
// should still error.

#[shader_module]
mod shader {
    const DIVISION_BY_ZERO: u32 = 1 / 0;
    //~^ ERROR: attempt to divide `1_u32` by zero

    const REMAINDER_BY_ZERO: u32 = 1 % 0;
    //~^ ERROR: attempt to calculate the remainder of `1_u32` with a divisor of zero

    const ADDITION_OVERFLOW: u32 = u32::MAX + 1;
    //~^ ERROR: attempt to compute `u32::MAX + 1_u32`, which would overflow

    const NEGATION_OVERFLOW: i32 = -i32::MIN;
    //~^ ERROR: attempt to negate `i32::MIN`, which would overflow

    const SHIFT_OVERFLOW: u32 = 1 << 32;
    //~^ ERROR: attempt to shift left by `32_i32`, which would overflow
}
