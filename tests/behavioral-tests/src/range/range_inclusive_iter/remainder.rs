#![cfg(feature = "test_range_range_inclusive_iter_remainder")]

use core::range::RangeInclusive;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    start: u32,
    last: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
        LAST: u32 as Uniform<u32>,
        PRECONSUME: u32 as Uniform<u32>,
        PRECONSUME_BACK: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut iter = RangeInclusive { start: *START, last: *LAST }.into_iter();
        let mut i = 0;

        while i < *PRECONSUME {
            iter.next();
            i += 1;
        }

        i = 0;

        while i < *PRECONSUME_BACK {
            iter.next_back();
            i += 1;
        }

        unsafe {
            *RESULT.as_mut_unchecked() = match iter.remainder() {
                Some(range) => Results { start: range.start, last: range.last },
                None => Results { start: NONE, last: NONE },
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(2, 6, 0, 0).await?, Results { start: 2, last: 6 });
    assert_eq!(runner.run(2, 6, 1, 2).await?, Results { start: 3, last: 4 });
    assert_eq!(runner.run(2, 5, 2, 1).await?, Results { start: 4, last: 4 });
    assert_eq!(
        runner.run(3, 3, 1, 0).await?,
        Results {
            start: NONE,
            last: NONE
        }
    );
    assert_eq!(
        runner.run(2, 4, 0, 3).await?,
        Results {
            start: NONE,
            last: NONE
        }
    );
    assert_eq!(
        runner.run(5, 2, 0, 0).await?,
        Results {
            start: NONE,
            last: NONE
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
