#![cfg(feature = "test_array_into_iter_try_fold")]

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
    next: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        VALUES: [u32; 4] as Storage<[u32; 4]>,
        BREAK_AT: u32 as Uniform<u32>,
        PRECONSUME: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut iter = IntoIterator::into_iter(*VALUES.as_ref());

        let mut i = 0;

        while i < *PRECONSUME {
            iter.next();
            i += 1;
        }

        let result: Result<u32, u32> = iter.try_fold(9, |acc, item| {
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

        let next = match iter.next() {
            Some(value) => value,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                is_ok,
                value,
                next,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let values = [1, 2, 3, 4];

    assert_eq!(
        runner.run(values, NONE, 0).await?,
        Results {
            is_ok: 1,
            value: 91234,
            next: NONE,
        }
    );
    assert_eq!(
        runner.run(values, 2, 0).await?,
        Results {
            is_ok: 0,
            value: 912,
            next: 3,
        }
    );
    assert_eq!(
        runner.run(values, 4, 0).await?,
        Results {
            is_ok: 0,
            value: 91234,
            next: NONE,
        }
    );
    assert_eq!(
        runner.run(values, 1, 4).await?,
        Results {
            is_ok: 1,
            value: 9,
            next: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
