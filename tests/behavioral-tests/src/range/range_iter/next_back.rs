#![cfg(feature = "test_range_range_iter_next_back")]

use core::range::Range;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

const NONE: u32 = u32::MAX;

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
        END: u32 as Uniform<u32>,
    },
    result: [u32; 5],
    shader: {
        let mut iter = Range {
            start: *START,
            end: *END,
        }
        .into_iter();

        unsafe {
            let result = RESULT.as_mut_unchecked();

            let mut i = 0;

            while i < 5 {
                *result.get_unchecked_mut(i) = match iter.next_back() {
                    Some(value) => value,
                    None => NONE,
                };

                i += 1;
            }
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(2, 5).await?, [4, 3, 2, NONE, NONE]);
    assert_eq!(runner.run(2, 3).await?, [2, NONE, NONE, NONE, NONE]);
    assert_eq!(runner.run(3, 3).await?, [NONE; 5]);
    assert_eq!(runner.run(5, 2).await?, [NONE; 5]);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
