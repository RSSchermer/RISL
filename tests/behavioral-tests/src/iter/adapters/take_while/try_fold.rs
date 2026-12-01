#![cfg(feature = "test_iter_adapters_take_while_try_fold")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    is_ok: u32,
    value: u32,
    resumed_value: u32,
    visited: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        A: [u32] as Storage<[u32]>,
        STOP: u32 as Uniform<u32>,
        BREAK_AT: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut visited = 0;
        let mut iter = A.iter().copied().take_while(|value| {
            visited = visited * 10 + *value;

            *value < *STOP
        });

        let mut calls = 0;

        let result: Result<u32, u32> = iter.try_fold(8, |acc, value| {
            let value = acc * 10 + value;

            calls += 1;

            if calls == *BREAK_AT {
                Err(value)
            } else {
                Ok(value)
            }
        });

        let (is_ok, value) = match result {
            Ok(value) => (1, value),
            Err(value) => (0, value),
        };

        let resumed_value = match iter.next() {
            Some(value) => value,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                is_ok,
                value,
                resumed_value,
                visited,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3, 1];

    // Accepting every item successfully folds them all in order and exhausts the source.
    assert_eq!(
        runner.run(a, 4, 0).await?,
        Results {
            is_ok: 1,
            value: 81231,
            resumed_value: NONE,
            visited: 1231,
        }
    );
    // A terminating item is visited by the take-while closure, but not folded; subsequent items are
    // not visited by either closure, nor by explicitly consuming the next item.
    assert_eq!(
        runner.run(a, 3, 0).await?,
        Results {
            is_ok: 1,
            value: 812,
            resumed_value: NONE,
            visited: 123,
        }
    );
    // An error on the first fold call leaves the adapter resumable at the second value, while
    // preserving the take-while closure's state.
    assert_eq!(
        runner.run(a, 4, 1).await?,
        Results {
            is_ok: 0,
            value: 81,
            resumed_value: 2,
            visited: 12,
        }
    );
    // An error on the final item is reported even though the source is then exhausted.
    assert_eq!(
        runner.run(a, 4, 4).await?,
        Results {
            is_ok: 0,
            value: 81231,
            resumed_value: NONE,
            visited: 1231,
        }
    );
    // Terminating on the first item preserves the initial accumulator without calling the fold
    // closure.
    assert_eq!(
        runner.run(a, 1, 1).await?,
        Results {
            is_ok: 1,
            value: 8,
            resumed_value: NONE,
            visited: 1,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
