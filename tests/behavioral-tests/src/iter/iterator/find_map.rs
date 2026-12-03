#![cfg(feature = "test_iter_iterator_find_map")]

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
    found: u32,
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

        let found = iter.find_map(|value| {
            visited = visited * 10 + value;

            if value % 2 == 0 {
                Some(value * 10 + 1)
            } else {
                None
            }
        });

        let found = if let Some(value) = found {
            value
        } else {
            NONE
        };

        let next_item = if let Some(value) = iter.next() {
            value
        } else {
            NONE
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                found,
                visited,
                next_item,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Returns None and visits every item in forward order when the closure always returns None.
    assert_eq!(
        runner.run(0, [1, 3, 5, 7]).await?,
        Results {
            found: NONE,
            visited: 91357,
            next_item: NONE,
        }
    );

    // Returns the first matching value and maps it. Resuming the iterator produces the subsequent
    // item.
    assert_eq!(
        runner.run(0, [1, 2, 4, 7]).await?,
        Results {
            found: 21,
            visited: 912,
            next_item: 4,
        }
    );

    // An exhausted iterator returns None without invoking the closure.
    assert_eq!(
        runner.run(4, [1, 2, 3, 4]).await?,
        Results {
            found: NONE,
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
