#![cfg(feature = "test_result_from_iter")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[gpu]
struct Collected {
    value: u32,
    len: u32,
}

#[gpu]
impl FromIterator<u32> for Collected {
    fn from_iter<I: IntoIterator<Item = u32>>(iter: I) -> Self {
        let mut result = Collected { value: 0, len: 0 };

        for value in iter {
            result.value = result.value * 10 + value;
            result.len += 1;
        }

        result
    }
}

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    value: u32,
    len: u32,
    error: u32,
    calls: u32,
    next: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        VALUES: [u32; 3] as Storage<[u32; 3]>,
        LEN: u32 as Uniform<u32>,
        ERROR_AT: u32 as Uniform<u32>,
        ERROR: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut iter = VALUES.iter().take(*LEN as usize).copied();
        let mut calls = 0;

        let collected: Result<Collected, u32> = iter.by_ref().map(|value| {
            let index = calls;
            calls += 1;

            if index >= *ERROR_AT { Err(*ERROR + index) } else { Ok(value) }
        }).collect();

        let (value, len, error) = match collected {
            Ok(collected) => (collected.value, collected.len, NONE),
            Err(error) => (NONE, NONE, error),
        };

        let next = iter.next().unwrap_or(NONE);

        unsafe {
            *RESULT.as_mut_unchecked() = Results { value, len, error, calls, next };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let values = [1, 2, 3];

    assert_eq!(
        runner.run(&values, 0, NONE, 7).await?,
        Results {
            value: 0,
            len: 0,
            error: NONE,
            calls: 0,
            next: NONE
        }
    );
    assert_eq!(
        runner.run(&values, 3, NONE, 7).await?,
        Results {
            value: 123,
            len: 3,
            error: NONE,
            calls: 3,
            next: NONE
        }
    );
    assert_eq!(
        runner.run(&values, 3, 1, 7).await?,
        Results {
            value: NONE,
            len: NONE,
            error: 8,
            calls: 2,
            next: 3
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
