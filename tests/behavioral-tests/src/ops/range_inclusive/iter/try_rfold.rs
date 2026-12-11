#![cfg(feature = "test_ops_range_inclusive_iter_try_rfold")]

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
    next_back_val: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
        END: u32 as Uniform<u32>,
        BREAK_AT: u32 as Uniform<u32>,
        PRECONSUME: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut iter = *START..=*END;
        let mut i = 0;

        while i < *PRECONSUME {
            iter.next_back();
            i += 1;
        }

        let result: Result<u32, u32> = iter.try_rfold(9, |acc, item| {
            let value = acc * 10 + item;

            if item == *BREAK_AT {
                Err(value)
            } else {
                Ok(value)
            }
        });

        let (is_ok, value) = match result {
            Ok(value) => (1, value),
            Err(value) => (0, value),
        };

        let next_back_val = match iter.next_back() {
            Some(value) => value,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                is_ok,
                value,
                next_back_val,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(2, 4, NONE, 0).await?,
        Results {
            is_ok: 1,
            value: 9432,
            next_back_val: NONE,
        }
    );
    assert_eq!(
        runner.run(2, 4, 3, 0).await?,
        Results {
            is_ok: 0,
            value: 943,
            next_back_val: 2,
        }
    );
    assert_eq!(
        runner.run(2, 4, 2, 0).await?,
        Results {
            is_ok: 0,
            value: 9432,
            next_back_val: NONE,
        }
    );
    assert_eq!(
        runner.run(3, 3, NONE, 0).await?,
        Results {
            is_ok: 1,
            value: 93,
            next_back_val: NONE,
        }
    );
    assert_eq!(
        runner.run(3, 3, 3, 0).await?,
        Results {
            is_ok: 0,
            value: 93,
            next_back_val: NONE,
        }
    );
    assert_eq!(
        runner.run(4, 2, NONE, 0).await?,
        Results {
            is_ok: 1,
            value: 9,
            next_back_val: NONE,
        }
    );
    assert_eq!(
        runner.run(2, 4, 2, 3).await?,
        Results {
            is_ok: 1,
            value: 9,
            next_back_val: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
