#![cfg(feature = "test_iter_step_isize_forward_unchecked")]

use std::error::Error;
use std::iter::Step;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

test_runner! {
    name: Runner,
    inputs: {
        START: i32 as Uniform<i32>,
        COUNT: u32 as Uniform<u32>,
    },
    result: i32,
    shader: {
        // Every test case keeps the result within isize (GPU32)'s range.
        let value = unsafe { isize::forward_unchecked(*START as isize, *COUNT as usize) };

        unsafe {
            *RESULT.as_mut_unchecked() = value as i32;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Advance by the requested number of steps within negative values.
    assert_eq!(runner.run(-7, 3).await?, -4);
    // Zero steps preserve the starting value.
    assert_eq!(runner.run(-7, 0).await?, -7);
    // Stepping exactly to the upper boundary is valid and returns isize::MAX (GPU32).
    assert_eq!(runner.run(i32::MAX - 3, 3).await?, i32::MAX);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
