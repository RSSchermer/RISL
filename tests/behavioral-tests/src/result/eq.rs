#![cfg(feature = "test_result_eq")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

test_runner! {
    name: Runner,
    inputs: {
        LEFT_IS_OK: u32 as Uniform<u32>,
        LEFT: u32 as Uniform<u32>,
        RIGHT_IS_OK: u32 as Uniform<u32>,
        RIGHT: u32 as Uniform<u32>,
    },
    result: u32,
    shader: {
        let left = if *LEFT_IS_OK != 0 { Ok(*LEFT) } else { Err(*LEFT) };
        let right = if *RIGHT_IS_OK != 0 { Ok(*RIGHT) } else { Err(*RIGHT) };

        unsafe {
            *RESULT.as_mut_unchecked() = left.eq(&right) as u32;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(1, 42, 1, 42).await?, 1);
    assert_eq!(runner.run(1, 42, 1, 43).await?, 0);
    assert_eq!(runner.run(0, 7, 0, 7).await?, 1);
    assert_eq!(runner.run(0, 7, 0, 9).await?, 0);
    assert_eq!(runner.run(1, 7, 0, 7).await?, 0);
    assert_eq!(runner.run(0, 7, 1, 7).await?, 0);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
