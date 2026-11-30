#![cfg(feature = "test_iter_adapters_skip_try_rfold")]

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
}

test_runner! {
    name: Runner,
    inputs: {
        A: [u32] as Storage<[u32]>,
        SKIP: u32 as Uniform<u32>,
        BREAK_AT: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut iter = A.iter().copied().skip(*SKIP as usize);

        let mut calls = 0;

        let result: Result<u32, u32> = iter.try_rfold(8, |acc, value| {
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

        let resumed_value = match iter.next_back() {
            Some(value) => value,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                is_ok,
                value,
                resumed_value,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3, 4];

    // A successful reverse fold after skipping zero items, folds all source items from the back.
    assert_eq!(
        runner.run(a, 0, 0).await?,
        Results {
            is_ok: 1,
            value: 84321,
            resumed_value: NONE,
        }
    );
    // A successful reverse fold after skipping one item, starts at the final source item and ends
    // the fold at the second source item.
    assert_eq!(
        runner.run(a, 1, 0).await?,
        Results {
            is_ok: 1,
            value: 8432,
            resumed_value: NONE,
        }
    );
    // After skipping one item, an error on the first reverse-folded item causes the iterator to
    // resume at the second item from the back.
    assert_eq!(
        runner.run(a, 1, 1).await?,
        Results {
            is_ok: 0,
            value: 84,
            resumed_value: 3,
        }
    );
    // An error on the final folded item stays an error even though iteration is exhausted.
    assert_eq!(
        runner.run(a, 1, 3).await?,
        Results {
            is_ok: 0,
            value: 8432,
            resumed_value: NONE,
        }
    );
    // Skipping past the end, then reverse folding, results in a successful fold that never calls
    // the closure.
    assert_eq!(
        runner.run(a, 6, 1).await?,
        Results {
            is_ok: 1,
            value: 8,
            resumed_value: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
