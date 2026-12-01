#![cfg(feature = "test_iter_adapters_take_while_fold")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    value: u32,
    visited: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        A: [u32] as Storage<[u32]>,
        STOP: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut visited = 0;
        let iter = A.iter().copied().take_while(|value| {
            visited = visited * 10 + *value;

            *value < *STOP
        });

        let value = iter.fold(8, |acc, value| acc * 10 + value);

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                value,
                visited,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3, 1];

    // Accepting every item folds them all in order and calls the take-while closure for every item.
    assert_eq!(
        runner.run(a, 4).await?,
        Results {
            value: 81231,
            visited: 1231,
        }
    );
    // A terminating item is visited by the take-while closure, but not folded; subsequent items are
    // not visited by either closure.
    assert_eq!(
        runner.run(a, 3).await?,
        Results {
            value: 812,
            visited: 123,
        }
    );
    // Rejecting the first item preserves the initial accumulator without calling the fold closure.
    assert_eq!(
        runner.run(a, 1).await?,
        Results {
            value: 8,
            visited: 1,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
