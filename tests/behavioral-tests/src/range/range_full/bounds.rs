#![cfg(feature = "test_range_range_full_bounds")]

use core::ops::{Bound, RangeBounds};
use core::range::RangeFull;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const UNBOUNDED_MARKER: u32 = 42;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    start_bound: u32,
    end_bound: u32,
}

test_runner! {
    name: Runner,
    inputs: {},
    result: Results,
    shader: {
        let range = RangeFull;
        let start = RangeBounds::<u32>::start_bound(&range);
        let end = RangeBounds::<u32>::end_bound(&range);

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                start_bound: match start {
                    Bound::Unbounded => UNBOUNDED_MARKER,
                    _ => 0,
                },
                end_bound: match end {
                    Bound::Unbounded => UNBOUNDED_MARKER,
                    _ => 0,
                },
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run().await?,
        Results {
            start_bound: UNBOUNDED_MARKER,
            end_bound: UNBOUNDED_MARKER,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
