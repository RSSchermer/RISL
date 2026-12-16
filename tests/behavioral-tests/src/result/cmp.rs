#![cfg(feature = "test_result_cmp")]

use std::cmp::Ordering;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

const LESS: u32 = 0;
const EQUAL: u32 = 1;
const GREATER: u32 = 2;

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

        let result = match left.cmp(&right) {
            Ordering::Less => LESS,
            Ordering::Equal => EQUAL,
            Ordering::Greater => GREATER,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = result;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(1, 2, 1, 7).await?, LESS);
    assert_eq!(runner.run(1, 7, 1, 7).await?, EQUAL);
    assert_eq!(runner.run(1, 7, 1, 2).await?, GREATER);
    assert_eq!(runner.run(0, 2, 0, 7).await?, LESS);
    assert_eq!(runner.run(0, 7, 0, 7).await?, EQUAL);
    assert_eq!(runner.run(0, 7, 0, 2).await?, GREATER);
    assert_eq!(runner.run(1, 7, 0, 2).await?, LESS);
    assert_eq!(runner.run(0, 2, 1, 7).await?, GREATER);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
