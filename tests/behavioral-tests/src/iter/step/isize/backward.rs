#![cfg(feature = "test_iter_step_isize_backward")]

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
        let value = isize::backward(*START as isize, *COUNT as usize);

        unsafe {
            *RESULT.as_mut_unchecked() = value as i32;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Stepping backward subtracts the requested count.
    assert_eq!(runner.run(7, 3).await?, 4);
    // A zero count leaves the starting value unchanged.
    assert_eq!(runner.run(-7, 0).await?, -7);
    // Stepping exactly to the lower boundary returns isize::MIN (GPU32).
    assert_eq!(runner.run(i32::MIN + 3, 3).await?, i32::MIN);
    // Underflow wraps to isize::MAX (GPU32).
    assert_eq!(runner.run(i32::MIN + 3, 4).await?, i32::MAX);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
