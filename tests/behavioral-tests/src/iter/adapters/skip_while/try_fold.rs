#![cfg(feature = "test_iter_adapters_skip_while_try_fold")]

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
        let mut iter = A.iter().copied().skip_while(|value| {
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

    // An immediately false predicate skips nothing; a successful fold consumes every item.
    assert_eq!(
        runner.run(a, 0, 0).await?,
        Results {
            is_ok: 1,
            value: 81231,
            resumed_value: NONE,
            visited: 1,
        }
    );
    // If skipping ends at 3, 3 itself and the subsequent item are successfully folded; the
    // skip-while closure is not called for the subsequent item.
    assert_eq!(
        runner.run(a, 3, 0).await?,
        Results {
            is_ok: 1,
            value: 831,
            resumed_value: NONE,
            visited: 123,
        }
    );
    // An error on the final folded item returns an error.
    assert_eq!(
        runner.run(a, 3, 2).await?,
        Results {
            is_ok: 0,
            value: 831,
            resumed_value: NONE,
            visited: 123,
        }
    );
    // Skipping every item produces the initial accumulator without calling the fold closure.
    assert_eq!(
        runner.run(a, 4, 1).await?,
        Results {
            is_ok: 1,
            value: 8,
            resumed_value: NONE,
            visited: 1231,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
