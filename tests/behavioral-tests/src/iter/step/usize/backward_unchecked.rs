#![cfg(feature = "test_iter_step_usize_backward_unchecked")]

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
        // Every test case keeps the result within usize's range.
        let value = unsafe { usize::backward_unchecked(*START as usize, *COUNT as usize) };

        unsafe {
            *RESULT.as_mut_unchecked() = value as u32;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Stepping backward subtracts the requested count within the valid range.
    assert_eq!(runner.run(7, 3).await?, 4);
    // A zero count leaves the starting value unchanged.
    assert_eq!(runner.run(7, 0).await?, 7);
    // Stepping exactly to the lower boundary is valid and returns zero.
    assert_eq!(runner.run(7, 7).await?, 0);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
