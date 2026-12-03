#![cfg(feature = "test_iter_iterator_try_reduce")]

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
    reduced: u32,
    error_value: u32,
    calls: u32,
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

        let mut calls = 0;

        let result: Result<Option<u32>, u32> = iter.try_reduce(|acc, value| {
            calls += 1;

            if value >= 5 {
                Err(value)
            } else {
                Ok(acc * 10 + value)
            }
        });

        let (is_ok, reduced, error_value) = match result {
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
                reduced,
                error_value,
                calls,
                next_item,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // When all items pass the predicate, reduces all items in forward order.
    assert_eq!(
        runner.run(0, [1, 2, 3, 4]).await?,
        Results {
            is_ok: 1,
            reduced: 1234,
            error_value: 0,
            calls: 3,
            next_item: NONE,
        }
    );

    // Stops at the first error, consuming the failing item. Resuming the iterator produces the
    // subsequent item.
    assert_eq!(
        runner.run(0, [1, 2, 7, 4]).await?,
        Results {
            is_ok: 0,
            reduced: NONE,
            error_value: 7,
            calls: 2,
            next_item: 4,
        }
    );

    // A single remaining item returns Ok(Some(item)) without invoking the closure.
    assert_eq!(
        runner.run(3, [1, 2, 3, 7]).await?,
        Results {
            is_ok: 1,
            reduced: 7,
            error_value: 0,
            calls: 0,
            next_item: NONE,
        }
    );

    // An exhausted iterator returns Ok(None) without invoking the closure.
    assert_eq!(
        runner.run(4, [1, 2, 3, 4]).await?,
        Results {
            is_ok: 1,
            reduced: NONE,
            error_value: 0,
            calls: 0,
            next_item: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
