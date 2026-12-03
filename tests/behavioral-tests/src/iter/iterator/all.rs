#![cfg(feature = "test_iter_iterator_all")]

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
    all_match: u32,
    visited: u32,
    next_item: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
        VALUES: [u32; 4] as Storage<[u32; 4]>,
    },
    result: Results,
    shader: {
        let mut iter = SimpleIter {
            values: VALUES.clone(),
            index: *START as usize,
        };

        let mut visited = 9;

        let all_match = iter.all(|value| {
            visited = visited * 10 + value;

            value % 2 == 0
        });

        let next_item = if let Some(value) = iter.next() {
            value
        } else {
            NONE
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                all_match: all_match as u32,
                visited,
                next_item,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Returns true and visits every item in forward order when all items match.
    assert_eq!(
        runner.run(0, [2, 4, 6, 8]).await?,
        Results {
            all_match: 1,
            visited: 92468,
            next_item: NONE,
        }
    );

    // Stops at the first nonmatching item, consuming it. Resuming the iterator produces the
    // subsequent item.
    assert_eq!(
        runner.run(0, [2, 4, 7, 8]).await?,
        Results {
            all_match: 0,
            visited: 9247,
            next_item: 8,
        }
    );

    // An exhausted iterator returns true without invoking the predicate.
    assert_eq!(
        runner.run(4, [1, 2, 3, 4]).await?,
        Results {
            all_match: 1,
            visited: 9,
            next_item: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
