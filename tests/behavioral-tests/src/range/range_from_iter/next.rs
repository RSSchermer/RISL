#![cfg(feature = "test_range_range_from_iter_next")]

use core::range::RangeFrom;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

const NONE: u32 = u32::MAX;

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
    },
    result: [u32; 4],
    shader: {
        let mut iter = RangeFrom { start: *START }.into_iter();

        unsafe {
            let result = RESULT.as_mut_unchecked();

            let mut i = 0;

            while i < 4 {
                *result.get_unchecked_mut(i) = match iter.next() {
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

    assert_eq!(runner.run(2).await?, [2, 3, 4, 5]);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
