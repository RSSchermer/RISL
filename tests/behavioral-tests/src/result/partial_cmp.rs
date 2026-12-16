#![cfg(feature = "test_result_partial_cmp")]

use std::cmp::Ordering;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

const LESS: u32 = 0;
const EQUAL: u32 = 1;
const GREATER: u32 = 2;
const NONE: u32 = u32::MAX;

test_runner! {
    name: Runner,
    inputs: {
        LEFT_IS_OK: u32 as Uniform<u32>,
        LEFT: f32 as Uniform<f32>,
        RIGHT_IS_OK: u32 as Uniform<u32>,
        RIGHT: f32 as Uniform<f32>,
    },
    result: u32,
    shader: {
        let left = if *LEFT_IS_OK != 0 { Ok(*LEFT) } else { Err(*LEFT) };
        let right = if *RIGHT_IS_OK != 0 { Ok(*RIGHT) } else { Err(*RIGHT) };

        let result = match left.partial_cmp(&right) {
            Some(Ordering::Less) => LESS,
            Some(Ordering::Equal) => EQUAL,
            Some(Ordering::Greater) => GREATER,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = result;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(1, 2.0, 1, 7.0).await?, LESS);
    assert_eq!(runner.run(1, 7.0, 1, 7.0).await?, EQUAL);
    assert_eq!(runner.run(1, 7.0, 1, 2.0).await?, GREATER);
    assert_eq!(runner.run(0, 2.0, 0, 7.0).await?, LESS);
    assert_eq!(runner.run(0, 7.0, 0, 7.0).await?, EQUAL);
    assert_eq!(runner.run(0, 7.0, 0, 2.0).await?, GREATER);
    assert_eq!(runner.run(1, 7.0, 0, 2.0).await?, LESS);
    assert_eq!(runner.run(0, 2.0, 1, 7.0).await?, GREATER);
    assert_eq!(runner.run(1, f32::NAN, 1, 7.0).await?, NONE);
    assert_eq!(runner.run(1, 7.0, 1, f32::NAN).await?, NONE);
    assert_eq!(runner.run(0, f32::NAN, 0, 7.0).await?, NONE);
    assert_eq!(runner.run(0, 7.0, 0, f32::NAN).await?, NONE);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
