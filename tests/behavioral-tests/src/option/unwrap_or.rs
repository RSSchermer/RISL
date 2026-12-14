#![cfg(feature = "test_option_unwrap_or")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

test_runner! {
    name: Runner,
    inputs: {
        HAS_VALUE: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        FALLBACK: u32 as Uniform<u32>,
    },
    result: u32,
    shader: {
        let option = if *HAS_VALUE != 0 {
            Some(*VALUE)
        } else {
            None
        };

        unsafe {
            *RESULT.as_mut_unchecked() = option.unwrap_or(*FALLBACK);
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(1, 42, 7).await?, 42);
    assert_eq!(runner.run(0, 42, 7).await?, 7);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
