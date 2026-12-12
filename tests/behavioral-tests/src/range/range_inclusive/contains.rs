#![cfg(feature = "test_range_range_inclusive_contains")]

use core::range::RangeInclusive;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

test_runner! {
    name: Runner,
    inputs: {
        START: f32 as Uniform<f32>,
        LAST: f32 as Uniform<f32>,
        ITEM: f32 as Uniform<f32>,
    },
    result: u32,
    shader: {
        let range = RangeInclusive { start: *START, last: *LAST };

        unsafe {
            *RESULT.as_mut_unchecked() = range.contains(&*ITEM) as u32;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(2.0, 5.0, 1.0).await?, 0);
    assert_eq!(runner.run(2.0, 5.0, 2.0).await?, 1);
    assert_eq!(runner.run(2.0, 5.0, 3.5).await?, 1);
    assert_eq!(runner.run(2.0, 5.0, 5.0).await?, 1);
    assert_eq!(runner.run(2.0, 5.0, 6.0).await?, 0);
    assert_eq!(runner.run(3.0, 3.0, 3.0).await?, 1);
    assert_eq!(runner.run(5.0, 2.0, 3.0).await?, 0);
    assert_eq!(runner.run(2.0, 5.0, f32::NAN).await?, 0);
    assert_eq!(runner.run(f32::NAN, 5.0, 3.0).await?, 0);
    assert_eq!(runner.run(2.0, f32::NAN, 3.0).await?, 0);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
