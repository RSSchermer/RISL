#![cfg(feature = "test_result_inspect_err")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    observed: u32,
    calls: u32,
    returned_ok: u32,
    returned_err: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        IS_OK: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        ERROR: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let result = if *IS_OK != 0 {
            Ok(*VALUE)
        } else {
            Err(*ERROR)
        };

        let mut calls = 0;
        let mut observed = NONE;

        let inspected = result.inspect_err(|error| {
            calls += 1;
            observed = *error;
        });

        let (returned_ok, returned_err) = match inspected {
            Ok(value) => (value, NONE),
            Err(error) => (NONE, error),
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { observed, calls, returned_ok, returned_err };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 42, 7).await?,
        Results {
            observed: NONE,
            calls: 0,
            returned_ok: 42,
            returned_err: NONE,
        }
    );
    assert_eq!(
        runner.run(0, 42, 7).await?,
        Results {
            observed: 7,
            calls: 1,
            returned_ok: NONE,
            returned_err: 7,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
