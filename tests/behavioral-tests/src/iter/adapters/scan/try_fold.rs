#![cfg(feature = "test_iter_adapters_scan_try_fold")]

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
        PRECONSUME: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut visited = 0;
        let mut iter = A.iter().copied().scan(0u32, |state, value| {
            visited = visited * 10 + value;
            *state += value;

            if value == *STOP {
                None
            } else {
                Some(*state)
            }
        });

        let mut i = 0;

        while i < *PRECONSUME {
            iter.next();
            i += 1;
        }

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

        // Resume only after a fold error, not after the scan closure may have returned None.
        let (is_ok, value, resumed_value) = match result {
            Ok(value) => (1, value, NONE),
            Err(value) => {
                let resumed_value = match iter.next() {
                    Some(value) => value,
                    None => NONE,
                };

                (0, value, resumed_value)
            }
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
    let a: &[u32] = &[1, 2, 3];

    // A successful fold consumes the accumulated scan outputs in forward order.
    assert_eq!(
        runner.run(a, 0, 0, 0).await?,
        Results {
            is_ok: 1,
            value: 8136,
            resumed_value: NONE,
            visited: 123,
        }
    );
    // Scan termination on the first input succeeds without calling the folding closure.
    assert_eq!(
        runner.run(a, 1, 1, 0).await?,
        Results {
            is_ok: 1,
            value: 8,
            resumed_value: NONE,
            visited: 1,
        }
    );
    // A terminating middle input is visited but never reaches the fold closure's second call.
    assert_eq!(
        runner.run(a, 2, 2, 0).await?,
        Results {
            is_ok: 1,
            value: 81,
            resumed_value: NONE,
            visited: 12,
        }
    );
    // A fold error short-circuits; resumption keeps the scan state, yielding 1 + 2 + 3.
    assert_eq!(
        runner.run(a, 0, 2, 0).await?,
        Results {
            is_ok: 0,
            value: 813,
            resumed_value: 6,
            visited: 123,
        }
    );
    // Preconsumption retains the scan state when switching from next to try_fold.
    assert_eq!(
        runner.run(a, 0, 0, 1).await?,
        Results {
            is_ok: 1,
            value: 836,
            resumed_value: NONE,
            visited: 123,
        }
    );
    // An exhausted source succeeds with the initial accumulator without invoking either closure.
    assert_eq!(
        runner.run(a, 0, 1, 3).await?,
        Results {
            is_ok: 1,
            value: 8,
            resumed_value: NONE,
            visited: 123,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
