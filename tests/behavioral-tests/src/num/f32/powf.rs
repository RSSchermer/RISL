#![cfg(feature = "test_num_f32_powf")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

test_runner! {
    name: Runner,
    inputs: {
        A: f32 as Uniform<f32>,
        B: f32 as Uniform<f32>,
    },
    result: f32,
    shader: {
        let res = (*A).powf(*B);

        unsafe {
            *RESULT.as_mut_unchecked() = res;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Allow small floating-point differences between GPU implementations.
    let result = runner.run(2.0, 3.0).await?;
    assert!((result - 8.0).abs() < 1e-6);

    let result = runner.run(9.0, 0.5).await?;
    assert!((result - 3.0).abs() < 1e-6);

    let result = runner.run(5.0, 0.0).await?;
    assert!((result - 1.0).abs() < 1e-6);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
