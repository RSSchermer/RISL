#![cfg(feature = "test_option_and")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

const NONE: u32 = u32::MAX;

test_runner! {
    name: Runner,
    inputs: {
        HAS_LEFT: u32 as Uniform<u32>,
        LEFT: u32 as Uniform<u32>,
        HAS_RIGHT: u32 as Uniform<u32>,
        RIGHT: u32 as Uniform<u32>,
    },
    result: u32,
    shader: {
        let left = if *HAS_LEFT != 0 { Some(*LEFT) } else { None };
        let right = if *HAS_RIGHT != 0 { Some(*RIGHT) } else { None };

        let result = match left.and(right) {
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

    assert_eq!(runner.run(1, 2, 1, 7).await?, 7);
    assert_eq!(runner.run(1, 2, 0, 7).await?, NONE);
    assert_eq!(runner.run(0, 2, 1, 7).await?, NONE);
    assert_eq!(runner.run(0, 2, 0, 7).await?, NONE);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
