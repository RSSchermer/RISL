#![cfg(feature = "test_result_and_then")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    returned_ok: u32,
    returned_err: u32,
    calls: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        IS_OK: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        ERROR: u32 as Uniform<u32>,
        CALLBACK_IS_OK: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let result = if *IS_OK != 0 { Ok(*VALUE) } else { Err(*ERROR) };
        let mut calls = 0;

        let result = result.and_then(|value| {
            calls += 1;

            if *CALLBACK_IS_OK != 0 {
                Ok(value + 1)
            } else {
                Err(value + 2)
            }
        });

        let (returned_ok, returned_err) = match result {
            Ok(value) => (value, NONE),
            Err(error) => (NONE, error),
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { returned_ok, returned_err, calls };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 42, 7, 1).await?,
        Results {
            returned_ok: 43,
            returned_err: NONE,
            calls: 1,
        }
    );
    assert_eq!(
        runner.run(1, 42, 7, 0).await?,
        Results {
            returned_ok: NONE,
            returned_err: 44,
            calls: 1,
        }
    );
    assert_eq!(
        runner.run(0, 42, 7, 1).await?,
        Results {
            returned_ok: NONE,
            returned_err: 7,
            calls: 0,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
