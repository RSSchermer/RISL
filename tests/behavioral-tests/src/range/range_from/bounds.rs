#![cfg(feature = "test_range_range_from_bounds")]

use core::ops::{Bound, RangeBounds};
use core::range::RangeFrom;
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
    ref_start_bound: u32,
    ref_end_bound: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let start = *START;
        let range = RangeFrom { start };
        let ref_range = RangeFrom { start: &start };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                start_bound: match RangeBounds::<u32>::start_bound(&range) {
                    Bound::Included(value) => *value,
                    _ => WRONG_BOUND,
                },
                end_bound: match RangeBounds::<u32>::end_bound(&range) {
                    Bound::Unbounded => UNBOUNDED_MARKER,
                    _ => WRONG_BOUND,
                },
                ref_start_bound: match RangeBounds::<u32>::start_bound(&ref_range) {
                    Bound::Included(value) => *value,
                    _ => WRONG_BOUND,
                },
                ref_end_bound: match RangeBounds::<u32>::end_bound(&ref_range) {
                    Bound::Unbounded => UNBOUNDED_MARKER,
                    _ => WRONG_BOUND,
                },
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(2).await?,
        Results {
            start_bound: 2,
            end_bound: UNBOUNDED_MARKER,
            ref_start_bound: 2,
            ref_end_bound: UNBOUNDED_MARKER,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
