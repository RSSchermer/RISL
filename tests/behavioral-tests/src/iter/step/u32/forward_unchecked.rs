#![cfg(feature = "test_iter_step_u32_forward_unchecked")]

use std::error::Error;
use std::iter::Step;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
        COUNT: u32 as Uniform<u32>,
    },
    result: u32,
    shader: {
        // Every test case keeps the result within u32's range.
        let value = unsafe { u32::forward_unchecked(*START, *COUNT as usize) };

        unsafe {
            *RESULT.as_mut_unchecked() = value;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Advance by the requested number of steps.
    assert_eq!(runner.run(7, 3).await?, 10);
    // Zero steps preserve the starting value.
    assert_eq!(runner.run(7, 0).await?, 7);
    // Stepping exactly to the upper boundary is valid and returns u32::MAX.
    assert_eq!(runner.run(u32::MAX - 3, 3).await?, u32::MAX);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
