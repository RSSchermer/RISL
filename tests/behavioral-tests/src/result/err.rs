#![cfg(feature = "test_result_err")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

const NONE: u32 = u32::MAX;

test_runner! {
    name: Runner,
    inputs: {
        IS_OK: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        ERROR: u32 as Uniform<u32>,
    },
    result: u32,
    shader: {
        let result = if *IS_OK != 0 {
            Ok(*VALUE)
        } else {
            Err(*ERROR)
        };

        let error = match result.err() {
            Some(error) => error,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = error;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(1, 42, 7).await?, NONE);
    assert_eq!(runner.run(0, 42, 7).await?, 7);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
