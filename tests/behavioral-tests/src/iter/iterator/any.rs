#![cfg(feature = "test_iter_iterator_any")]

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
    any_match: u32,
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

        let any_match = iter.any(|value| {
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
                any_match: any_match as u32,
                visited,
                next_item,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Returns false and visits every item in forward order when no item matches.
    assert_eq!(
        runner.run(0, [1, 3, 5, 7]).await?,
        Results {
            any_match: 0,
            visited: 91357,
            next_item: NONE,
        }
    );

    // Stops at the first matching item, consuming it. Resuming the iterator produces the
    // subsequent item.
    assert_eq!(
        runner.run(0, [1, 3, 6, 7]).await?,
        Results {
            any_match: 1,
            visited: 9136,
            next_item: 7,
        }
    );

    // An exhausted iterator returns false without invoking the predicate.
    assert_eq!(
        runner.run(4, [1, 2, 3, 4]).await?,
        Results {
            any_match: 0,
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
