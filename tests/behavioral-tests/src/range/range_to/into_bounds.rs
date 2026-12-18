#![cfg(feature = "test_range_range_to_into_bounds")]

use core::ops::{Bound, IntoBounds};
use core::range::RangeTo;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const WRONG_BOUND: u32 = u32::MAX;
const UNBOUNDED_MARKER: u32 = 42;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    start_bound: u32,
    end_bound: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        END: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let range = RangeTo { end: *END };
        let (start, end) = range.into_bounds();

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                start_bound: match start {
                    Bound::Unbounded => UNBOUNDED_MARKER,
                    _ => WRONG_BOUND,
                },
                end_bound: match end {
                    Bound::Excluded(value) => value,
                    _ => WRONG_BOUND,
                },
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(5).await?,
        Results {
            start_bound: UNBOUNDED_MARKER,
            end_bound: 5,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
