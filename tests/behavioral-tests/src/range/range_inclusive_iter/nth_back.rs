#![cfg(feature = "test_range_range_inclusive_iter_nth_back")]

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
    nth_back: u32,
    next: u32,
    next_back: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
        END: u32 as Uniform<u32>,
        N: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut iter = RangeInclusive {
            start: *START,
            last: *END,
        }
        .into_iter();

        let value = match iter.nth_back(*N as usize) {
            Some(value) => value,
            None => NONE,
        };

        let next_val = match iter.next() {
            Some(value) => value,
            None => NONE,
        };

        let next_back_val = match iter.next_back() {
            Some(value) => value,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                nth_back: value,
                next: next_val,
                next_back: next_back_val,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(2, 6, 0).await?,
        Results {
            nth_back: 6,
            next: 2,
            next_back: 5,
        }
    );
    assert_eq!(
        runner.run(2, 6, 2).await?,
        Results {
            nth_back: 4,
            next: 2,
            next_back: 3,
        }
    );
    assert_eq!(
        runner.run(2, 6, 4).await?,
        Results {
            nth_back: 2,
            next: NONE,
            next_back: NONE,
        }
    );
    assert_eq!(
        runner.run(2, 6, 5).await?,
        Results {
            nth_back: NONE,
            next: NONE,
            next_back: NONE,
        }
    );
    assert_eq!(
        runner.run(3, 3, 0).await?,
        Results {
            nth_back: 3,
            next: NONE,
            next_back: NONE,
        }
    );
    assert_eq!(
        runner.run(5, 2, 1).await?,
        Results {
            nth_back: NONE,
            next: NONE,
            next_back: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
