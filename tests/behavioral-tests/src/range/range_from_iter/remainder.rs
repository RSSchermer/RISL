#![cfg(feature = "test_range_range_from_iter_remainder")]

use core::range::RangeFrom;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
        PRECONSUME: u32 as Uniform<u32>,
    },
    result: u32,
    shader: {
        let mut iter = RangeFrom { start: *START }.into_iter();
        let mut i = 0;

        while i < *PRECONSUME {
            iter.next();
            i += 1;
        }

        let remainder = iter.remainder();

        unsafe {
            *RESULT.as_mut_unchecked() = remainder.start;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(2, 0).await?, 2);
    assert_eq!(runner.run(2, 3).await?, 5);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
