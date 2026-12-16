#![cfg(feature = "test_result_product")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;
const NO_NEXT: f32 = f32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    value: f32,
    error: u32,
    calls: u32,
    next: f32,
}

test_runner! {
    name: Runner,
    inputs: {
        VALUES: [f32; 3] as Storage<[f32; 3]>,
        LEN: u32 as Uniform<u32>,
        ERROR_AT: u32 as Uniform<u32>,
        ERROR: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut iter = VALUES.iter().take(*LEN as usize).copied();

        let mut calls = 0;

        let product: Result<f32, u32> = iter.by_ref().map(|value| {
            let index = calls;

            calls += 1;

            if index >= *ERROR_AT { Err(*ERROR + index) } else { Ok(value) }
        }).product();

        let (value, error) = match product {
            Ok(value) => (value, NONE),
            Err(error) => (0.0, error),
        };

        let next = iter.next().unwrap_or(NO_NEXT);

        unsafe {
            *RESULT.as_mut_unchecked() = Results { value, error, calls, next };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let values = [2.0, 3.0, 4.0];

    assert_eq!(
        runner.run(&values, 0, NONE, 7).await?,
        Results {
            value: 1.0,
            error: NONE,
            calls: 0,
            next: NO_NEXT
        }
    );
    assert_eq!(
        runner.run(&values, 3, NONE, 7).await?,
        Results {
            value: 24.0,
            error: NONE,
            calls: 3,
            next: NO_NEXT
        }
    );
    assert_eq!(
        runner.run(&values, 3, 1, 7).await?,
        Results {
            value: 0.0,
            error: 8,
            calls: 2,
            next: 4.0
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
