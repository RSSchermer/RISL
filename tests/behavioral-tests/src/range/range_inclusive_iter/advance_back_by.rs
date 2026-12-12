#![cfg(feature = "test_range_range_inclusive_iter_advance_back_by")]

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
    remainder: u32,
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
        let res = iter.advance_back_by(*N as usize);

        let rem = match res {
            Ok(()) => 0,
            Err(n) => n.get() as u32,
        };

        let next_back_val = match iter.next_back() {
            Some(value) => value,
            None => NONE,
        };

        let next_val = match iter.next() {
            Some(value) => value,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                remainder: rem,
                next: next_val,
                next_back: next_back_val,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(2, 7, 0).await?,
        Results {
            remainder: 0,
            next: 2,
            next_back: 7,
        }
    );
    assert_eq!(
        runner.run(2, 7, 2).await?,
        Results {
            remainder: 0,
            next: 2,
            next_back: 5,
        }
    );
    assert_eq!(
        runner.run(2, 7, 6).await?,
        Results {
            remainder: 0,
            next: NONE,
            next_back: NONE,
        }
    );
    assert_eq!(
        runner.run(2, 7, 7).await?,
        Results {
            remainder: 1,
            next: NONE,
            next_back: NONE,
        }
    );
    assert_eq!(
        runner.run(3, 3, 0).await?,
        Results {
            remainder: 0,
            next: NONE,
            next_back: 3,
        }
    );
    assert_eq!(
        runner.run(3, 3, 1).await?,
        Results {
            remainder: 0,
            next: NONE,
            next_back: NONE,
        }
    );
    assert_eq!(
        runner.run(3, 3, 2).await?,
        Results {
            remainder: 1,
            next: NONE,
            next_back: NONE,
        }
    );
    assert_eq!(
        runner.run(5, 2, 0).await?,
        Results {
            remainder: 0,
            next: NONE,
            next_back: NONE,
        }
    );
    assert_eq!(
        runner.run(5, 2, 2).await?,
        Results {
            remainder: 2,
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
