#![cfg(feature = "test_result_is_err_and")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    is_err_and: u32,
    calls: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        IS_OK: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        ERROR: u32 as Uniform<u32>,
        THRESHOLD: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let result = if *IS_OK != 0 {
            Ok(*VALUE)
        } else {
            Err(*ERROR)
        };

        let mut calls = 0;

        let is_err_and = result.is_err_and(|error| {
            calls += 1;

            error > *THRESHOLD
        }) as u32;

        unsafe {
            *RESULT.as_mut_unchecked() = Results { is_err_and, calls };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(0, 3, 7, 5).await?,
        Results {
            is_err_and: 1,
            calls: 1,
        }
    );
    assert_eq!(
        runner.run(0, 7, 3, 5).await?,
        Results {
            is_err_and: 0,
            calls: 1,
        }
    );
    assert_eq!(
        runner.run(1, 3, 7, 5).await?,
        Results {
            is_err_and: 0,
            calls: 0,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
