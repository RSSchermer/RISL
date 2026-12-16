#![cfg(feature = "test_result_as_ref")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[gpu]
struct Value(u32);

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    borrowed_ok: u32,
    borrowed_err: u32,
    stored_ok: u32,
    stored_err: u32,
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
            Ok(Value(*VALUE))
        } else {
            Err(Value(*ERROR))
        };

        let (borrowed_ok, borrowed_err) = match result.as_ref() {
            Ok(value) => (value.0, NONE),
            Err(error) => (NONE, error.0),
        };

        let (stored_ok, stored_err) = match result {
            Ok(value) => (value.0, NONE),
            Err(error) => (NONE, error.0),
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                borrowed_ok,
                borrowed_err,
                stored_ok,
                stored_err,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 42, 7).await?,
        Results {
            borrowed_ok: 42,
            borrowed_err: NONE,
            stored_ok: 42,
            stored_err: NONE,
        }
    );
    assert_eq!(
        runner.run(0, 42, 7).await?,
        Results {
            borrowed_ok: NONE,
            borrowed_err: 7,
            stored_ok: NONE,
            stored_err: 7,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
