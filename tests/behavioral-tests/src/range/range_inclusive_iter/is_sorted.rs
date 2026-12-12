#![cfg(feature = "test_range_range_inclusive_iter_is_sorted")]

use core::range::RangeInclusive;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
        END: u32 as Uniform<u32>,
    },
    result: u32,
    shader: {
        let iter = RangeInclusive {
            start: *START,
            last: *END,
        }
        .into_iter();

        unsafe {
            *RESULT.as_mut_unchecked() = iter.is_sorted() as u32;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(2, 5).await?, 1);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
