#![cfg(feature = "test_assume")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

test_runner! {
    name: Runner,
    inputs: {
        VALUE: u32 as Uniform<u32>,
    },
    result: u32,
    shader: {
        let mut value = *VALUE;

        unsafe {
            std::intrinsics::assume({
                value += 1;

                value < 100
            });

            *RESULT.as_mut_unchecked() = value + 1;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Both the bool's mutation and the statements after Assume must be preserved.
    assert_eq!(runner.run(7).await?, 9);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
