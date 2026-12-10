#![cfg(feature = "test_iter_iterator_min")]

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

        let result = if let Some(value) = iter.min() {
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

    // Finds the minimum item.
    assert_eq!(runner.run(0, [7, 3, 3, 9]).await?, 3);
    // A single remaining item is always the minimum item.
    assert_eq!(runner.run(3, [7, 3, 3, 9]).await?, 9);
    // An exhausted iterator has no minimum item.
    assert_eq!(runner.run(4, [7, 3, 3, 9]).await?, NONE);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
