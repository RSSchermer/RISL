#![cfg(feature = "test_range_range_iter")]

use core::range::Range;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    first: u32,
    second: u32,
    restarted: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
        END: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let range = Range { start: *START, end: *END };
        let mut iter = range.iter();

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                first: iter.next().unwrap_or(NONE),
                second: iter.next().unwrap_or(NONE),
                restarted: range.iter().next().unwrap_or(NONE),
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(2, 5).await?,
        Results {
            first: 2,
            second: 3,
            restarted: 2,
        }
    );
    assert_eq!(
        runner.run(3, 3).await?,
        Results {
            first: NONE,
            second: NONE,
            restarted: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
