#![cfg(feature = "test_ops_range_inclusive_bounds")]

use std::error::Error;
use std::ops::{Bound, RangeBounds};

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const EXCLUDED_MARKER: u32 = u32::MAX;
const UNBOUNDED_MARKER: u32 = u32::MAX - 1;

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
        END: u32 as Uniform<u32>,
        PRECONSUME: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let start = *START;
        let end = *END;
        let mut range = start..=end;
        let ref_range = &start..=&end;

        let mut i = 0;

        while i < *PRECONSUME {
            range.next();
            i += 1;
        }

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                start_bound: match RangeBounds::<u32>::start_bound(&range) {
                    Bound::Included(value) => *value,
                    Bound::Excluded(_) => EXCLUDED_MARKER,
                    Bound::Unbounded => UNBOUNDED_MARKER,
                },
                end_bound: match RangeBounds::<u32>::end_bound(&range) {
                    Bound::Included(value) => *value,
                    Bound::Excluded(_) => EXCLUDED_MARKER,
                    Bound::Unbounded => UNBOUNDED_MARKER,
                },
                ref_start_bound: match RangeBounds::<u32>::start_bound(&ref_range) {
                    Bound::Included(value) => *value,
                    Bound::Excluded(_) => EXCLUDED_MARKER,
                    Bound::Unbounded => UNBOUNDED_MARKER,
                },
                ref_end_bound: match RangeBounds::<u32>::end_bound(&ref_range) {
                    Bound::Included(value) => *value,
                    Bound::Excluded(_) => EXCLUDED_MARKER,
                    Bound::Unbounded => UNBOUNDED_MARKER,
                },
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(2, 5, 0).await?,
        Results {
            start_bound: 2,
            end_bound: 5,
            ref_start_bound: 2,
            ref_end_bound: 5,
        }
    );
    assert_eq!(
        runner.run(3, 3, 1).await?,
        Results {
            start_bound: 4,
            end_bound: 3,
            ref_start_bound: 3,
            ref_end_bound: 3,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
