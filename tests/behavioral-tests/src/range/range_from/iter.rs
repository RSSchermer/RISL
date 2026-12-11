#![cfg(feature = "test_range_range_from_iter")]

use core::range::RangeFrom;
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
    },
    result: Results,
    shader: {
        let range = RangeFrom { start: *START };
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
        runner.run(2).await?,
        Results {
            first: 2,
            second: 3,
            restarted: 2,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
