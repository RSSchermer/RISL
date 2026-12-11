#![cfg(feature = "test_range_range_iter_remainder")]

use core::range::Range;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    start: u32,
    end: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
        END: u32 as Uniform<u32>,
        PRECONSUME: u32 as Uniform<u32>,
        PRECONSUME_BACK: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut iter = Range { start: *START, end: *END }.into_iter();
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

        let remainder = iter.remainder();

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                start: remainder.start,
                end: remainder.end,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(2, 7, 0, 0).await?, Results { start: 2, end: 7 });
    assert_eq!(runner.run(2, 7, 1, 2).await?, Results { start: 3, end: 5 });
    assert_eq!(runner.run(2, 4, 2, 0).await?, Results { start: 4, end: 4 });
    assert_eq!(runner.run(5, 2, 0, 0).await?, Results { start: 5, end: 2 });

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
