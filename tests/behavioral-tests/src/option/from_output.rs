#![cfg(feature = "test_option_from_output")]

use std::error::Error;
use std::ops::Try;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

const NONE: u32 = u32::MAX;

test_runner! {
    name: Runner,
    inputs: {
        VALUE: u32 as Uniform<u32>,
    },
    result: u32,
    shader: {
        let option = <Option<u32> as Try>::from_output(*VALUE);

        unsafe {
            *RESULT.as_mut_unchecked() = option.unwrap_or(NONE);
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(42).await?, 42);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
