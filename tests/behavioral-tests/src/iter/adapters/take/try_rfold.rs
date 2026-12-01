#![cfg(feature = "test_iter_adapters_take_try_rfold")]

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
        TAKE: u32 as Uniform<u32>,
        BREAK_AT: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut iter = A.iter().copied().take(*TAKE as usize);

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

    // A successful reverse fold consumes only the taken items in reverse order.
    assert_eq!(
        runner.run(a, 2, 0).await?,
        Results {
            is_ok: 1,
            value: 821,
            resumed_value: NONE,
        }
    );
    // An error on the first reverse-folded item resumes at the second-to-last taken item.
    assert_eq!(
        runner.run(a, 2, 1).await?,
        Results {
            is_ok: 0,
            value: 82,
            resumed_value: 1,
        }
    );
    // An error on the final taken item stays an error after exhaustion.
    assert_eq!(
        runner.run(a, 2, 2).await?,
        Results {
            is_ok: 0,
            value: 821,
            resumed_value: NONE,
        }
    );
    // Taking zero items succeeds without calling the reverse-fold closure.
    assert_eq!(
        runner.run(a, 0, 1).await?,
        Results {
            is_ok: 1,
            value: 8,
            resumed_value: NONE,
        }
    );
    // Taking more than the number of items in the source successfully reverse-folds every item in
    // the source.
    assert_eq!(
        runner.run(a, 6, 0).await?,
        Results {
            is_ok: 1,
            value: 84321,
            resumed_value: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
