#![cfg(feature = "test_iter_iterator_is_partitioned")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

use crate::iter::iterator::SimpleIter;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    is_partitioned: u32,
    visited: u32,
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
        let mut visited = 9;
        let mut calls = 0;

        let is_partitioned = iter.is_partitioned(|value| {
            visited = visited * 10 + value;
            calls += 1;

            value % 2 == 0
        });

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                is_partitioned: is_partitioned as u32,
                visited,
                calls,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Returns true and visits all items when all matching items precede all nonmatching items.
    assert_eq!(
        runner.run(0, [2, 4, 1, 3]).await?,
        Results {
            is_partitioned: 1,
            visited: 92413,
            calls: 4,
        }
    );

    // A matching item after a nonmatching item returns false without visiting the remaining items.
    assert_eq!(
        runner.run(0, [2, 1, 4, 3]).await?,
        Results {
            is_partitioned: 0,
            visited: 9214,
            calls: 3,
        }
    );

    // An exhausted iterator is considered partitioned without invoking the predicate.
    assert_eq!(
        runner.run(4, [1, 2, 3, 4]).await?,
        Results {
            is_partitioned: 1,
            visited: 9,
            calls: 0,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
