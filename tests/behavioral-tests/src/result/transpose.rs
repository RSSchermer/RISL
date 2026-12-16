#![cfg(feature = "test_result_transpose")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const VARIANT_OK_SOME: u32 = 0;
const VARIANT_OK_NONE: u32 = 1;
const VARIANT_ERR: u32 = 2;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    returned_ok: u32,
    returned_err: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        VARIANT: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        ERROR: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let result = match *VARIANT {
            VARIANT_OK_SOME => Ok(Some(*VALUE)),
            VARIANT_OK_NONE => Ok(None),
            _ => Err(*ERROR),
        };

        let (returned_ok, returned_err) = match result.transpose() {
            Some(Ok(value)) => (value, NONE),
            Some(Err(error)) => (NONE, error),
            None => (NONE, NONE),
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { returned_ok, returned_err };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(VARIANT_OK_SOME, 42, 7).await?,
        Results {
            returned_ok: 42,
            returned_err: NONE,
        }
    );
    assert_eq!(
        runner.run(VARIANT_OK_NONE, 42, 7).await?,
        Results {
            returned_ok: NONE,
            returned_err: NONE,
        }
    );
    assert_eq!(
        runner.run(VARIANT_ERR, 42, 7).await?,
        Results {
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
