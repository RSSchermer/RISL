#![cfg(feature = "test_iter_iterator_reduce")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

use crate::iter::iterator::SimpleIter;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    reduced: u32,
    calls: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
        VALUES: [u32; 4] as Storage<[u32; 4]>,
    },
    result: Results,
    shader: {
        let iter = SimpleIter {
            values: VALUES.clone(),
            index: *START as usize,
        };

        let mut calls = 0;

        let reduced = iter.reduce(|acc, value| {
            calls += 1;

            acc * 10 + value
        });

        let reduced = if let Some(value) = reduced {
            value
        } else {
            NONE
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { reduced, calls };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Reduces all items in forward order.
    assert_eq!(
        runner.run(0, [1, 2, 3, 4]).await?,
        Results {
            reduced: 1234,
            calls: 3,
        }
    );

    // A single remaining item is returned without invoking the closure.
    assert_eq!(
        runner.run(3, [1, 2, 3, 4]).await?,
        Results {
            reduced: 4,
            calls: 0,
        }
    );

    // An exhausted iterator returns None without invoking the closure.
    assert_eq!(
        runner.run(4, [1, 2, 3, 4]).await?,
        Results {
            reduced: NONE,
            calls: 0,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
