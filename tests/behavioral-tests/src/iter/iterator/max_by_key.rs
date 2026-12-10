#![cfg(feature = "test_iter_iterator_max_by_key")]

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
    maximum: u32,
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

        let maximum = iter.max_by_key(|value| {
            calls += 1;

            *value % 10
        });

        let maximum = if let Some(value) = maximum {
            value
        } else {
            NONE
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { maximum, calls };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Compares computed keys and returns the last item when the maximum keys tie.
    assert_eq!(
        runner.run(0, [42, 19, 39, 7]).await?,
        Results {
            maximum: 39,
            calls: 4,
        }
    );

    // A single remaining item invokes the closure once and is always the maximum item.
    assert_eq!(
        runner.run(3, [42, 19, 39, 7]).await?,
        Results {
            maximum: 7,
            calls: 1,
        }
    );

    // An exhausted iterator returns None without invoking the closure.
    assert_eq!(
        runner.run(4, [42, 19, 39, 7]).await?,
        Results {
            maximum: NONE,
            calls: 0,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
