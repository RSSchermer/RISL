#![cfg(feature = "test_iter_iterator_try_find")]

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
    is_ok: u32,
    found: u32,
    error_value: u32,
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

        let result: Result<Option<u32>, u32> = iter.try_find(|value| {
            visited = visited * 10 + *value;

            if *value >= 7 {
                Err(*value)
            } else {
                Ok(*value % 2 == 0)
            }
        });

        let (is_ok, found, error_value) = match result {
            Ok(Some(value)) => (1, value, 0),
            Ok(None) => (1, NONE, 0),
            Err(value) => (0, NONE, value),
        };

        let next_item = if let Some(value) = iter.next() {
            value
        } else {
            NONE
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                is_ok,
                found,
                error_value,
                visited,
                next_item,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Returns the first matching item, consuming it without reaching a later error. Resuming the
    // iterator produces the subsequent item.
    assert_eq!(
        runner.run(0, [1, 2, 4, 7]).await?,
        Results {
            is_ok: 1,
            found: 2,
            error_value: 0,
            visited: 912,
            next_item: 4,
        }
    );

    // Stops at the first error, consuming the failing item without reaching a later match. Resuming
    // the iterator produces the subsequent item.
    assert_eq!(
        runner.run(0, [1, 3, 7, 4]).await?,
        Results {
            is_ok: 0,
            found: NONE,
            error_value: 7,
            visited: 9137,
            next_item: 4,
        }
    );

    // Returns Ok(None) and visits every item in forward order when no item matches.
    assert_eq!(
        runner.run(0, [1, 3, 5, 3]).await?,
        Results {
            is_ok: 1,
            found: NONE,
            error_value: 0,
            visited: 91353,
            next_item: NONE,
        }
    );

    // An exhausted iterator returns Ok(None) without invoking the predicate.
    assert_eq!(
        runner.run(4, [1, 2, 3, 4]).await?,
        Results {
            is_ok: 1,
            found: NONE,
            error_value: 0,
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
