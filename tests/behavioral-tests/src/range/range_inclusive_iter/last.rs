#![cfg(feature = "test_range_range_inclusive_iter_last")]

use core::range::RangeInclusive;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

const NONE: u32 = u32::MAX;

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
        END: u32 as Uniform<u32>,
        PRECONSUME_BACK: u32 as Uniform<u32>,
    },
    result: u32,
    shader: {
        let mut iter = RangeInclusive {
            start: *START,
            last: *END,
        }
        .into_iter();
        
        let mut i = 0;

        while i < *PRECONSUME_BACK {
            iter.next_back();
            i += 1;
        }

        let result = match iter.last() {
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

    assert_eq!(runner.run(2, 4, 0).await?, 4);
    assert_eq!(runner.run(3, 3, 0).await?, 3);
    assert_eq!(runner.run(5, 2, 0).await?, NONE);
    assert_eq!(runner.run(2, 4, 1).await?, 3);
    assert_eq!(runner.run(3, 3, 1).await?, NONE);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
