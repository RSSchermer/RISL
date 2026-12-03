#![cfg(feature = "test_iter_iterator_try_for_each")]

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

        let result: Result<(), u32> = iter.try_for_each(|value| {
            visited = visited * 10 + value;

            if value >= 5 {
                Err(value)
            } else {
                Ok(())
            }
        });

        let (is_ok, error_value) = match result {
            Ok(()) => (1, 0),
            Err(value) => (0, value),
        };

        let next_item = if let Some(value) = iter.next() {
            value
        } else {
            NONE
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                is_ok,
                error_value,
                visited,
                next_item,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Visit every item in forward order and return success when the closure always succeeds.
    assert_eq!(
        runner.run(0, [1, 2, 3, 4]).await?,
        Results {
            is_ok: 1,
            error_value: 0,
            visited: 91234,
            next_item: NONE,
        }
    );

    // Stops at the first error, consuming the failing item. Resuming the iterator produces the
    // subsequent item.
    assert_eq!(
        runner.run(0, [1, 2, 7, 4]).await?,
        Results {
            is_ok: 0,
            error_value: 7,
            visited: 9127,
            next_item: 4,
        }
    );

    // An exhausted iterator succeeds without invoking the closure.
    assert_eq!(
        runner.run(4, [1, 2, 3, 4]).await?,
        Results {
            is_ok: 1,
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
