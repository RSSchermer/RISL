#![cfg(feature = "test_iter_iterator_max")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;

use crate::iter::iterator::SimpleIter;

const NONE: u32 = u32::MAX;

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
        VALUES: [u32; 4] as Storage<[u32; 4]>,
    },
    result: u32,
    shader: {
        let iter = SimpleIter {
            values: VALUES.clone(),
            index: *START as usize,
        };

        let result = if let Some(value) = iter.max() {
            value
        } else {
            NONE
        };

        unsafe {
            *RESULT.as_mut_unchecked() = result;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Finds the maximum item.
    assert_eq!(runner.run(0, [3, 9, 9, 7]).await?, 9);
    // A single remaining item is always the maximum item.
    assert_eq!(runner.run(3, [3, 9, 9, 7]).await?, 7);
    // An exhausted iterator has no maximum item.
    assert_eq!(runner.run(4, [3, 9, 9, 7]).await?, NONE);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
