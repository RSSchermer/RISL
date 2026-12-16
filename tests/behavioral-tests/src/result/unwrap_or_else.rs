#![cfg(feature = "test_result_unwrap_or_else")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    value: u32,
    calls: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        IS_OK: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        ERROR: u32 as Uniform<u32>,
        DELTA: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let result = if *IS_OK != 0 {
            Ok(*VALUE)
        } else {
            Err(*ERROR)
        };

        let mut calls = 0;

        let value = result.unwrap_or_else(|error| {
            calls += 1;

            error + *DELTA
        });

        unsafe {
            *RESULT.as_mut_unchecked() = Results { value, calls };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 42, 7, 99).await?,
        Results {
            value: 42,
            calls: 0,
        }
    );
    assert_eq!(
        runner.run(0, 42, 7, 99).await?,
        Results {
            value: 106,
            calls: 1,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
