#![cfg(feature = "test_result_unwrap_err_unchecked")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

test_runner! {
    name: Runner,
    inputs: {
        ERROR: u32 as Uniform<u32>,
    },
    result: u32,
    shader: {
        let result: Result<u32, u32> = Err(*ERROR);

        unsafe {
            *RESULT.as_mut_unchecked() = result.unwrap_err_unchecked();
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(7).await?, 7);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
