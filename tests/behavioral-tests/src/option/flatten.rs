#![cfg(feature = "test_option_flatten")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

const NONE: u32 = u32::MAX;

test_runner! {
    name: Runner,
    inputs: {
        HAS_OUTER: u32 as Uniform<u32>,
        HAS_INNER: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
    },
    result: u32,
    shader: {
        let option = if *HAS_OUTER != 0 {
            Some(if *HAS_INNER != 0 { Some(*VALUE) } else { None })
        } else {
            None
        };

        let result = match option.flatten() {
            Some(value) => value,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = result;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(1, 1, 42).await?, 42);
    assert_eq!(runner.run(1, 0, 42).await?, NONE);
    assert_eq!(runner.run(0, 1, 42).await?, NONE);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
