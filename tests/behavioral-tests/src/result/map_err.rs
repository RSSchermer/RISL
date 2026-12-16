#![cfg(feature = "test_result_map_err")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    mapped_ok: u32,
    mapped_err: u32,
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

        let mapped = result.map_err(|error| {
            calls += 1;

            error + *DELTA
        });

        let (mapped_ok, mapped_err) = match mapped {
            Ok(value) => (value, NONE),
            Err(error) => (NONE, error),
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { mapped_ok, mapped_err, calls };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 42, 7, 5).await?,
        Results {
            mapped_ok: 42,
            mapped_err: NONE,
            calls: 0,
        }
    );
    assert_eq!(
        runner.run(0, 42, 7, 5).await?,
        Results {
            mapped_ok: NONE,
            mapped_err: 12,
            calls: 1,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
