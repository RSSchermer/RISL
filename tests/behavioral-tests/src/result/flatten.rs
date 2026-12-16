#![cfg(feature = "test_result_flatten")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const VARIANT_INNER_OK: u32 = 0;
const VARIANT_INNER_ERR: u32 = 1;
const VARIANT_OUTER_ERR: u32 = 2;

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
        INNER_ERROR: u32 as Uniform<u32>,
        OUTER_ERROR: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let result = match *VARIANT {
            VARIANT_INNER_OK => Ok(Ok(*VALUE)),
            VARIANT_INNER_ERR => Ok(Err(*INNER_ERROR)),
            _ => Err(*OUTER_ERROR),
        };

        let (returned_ok, returned_err) = match result.flatten() {
            Ok(value) => (value, NONE),
            Err(error) => (NONE, error),
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { returned_ok, returned_err };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(VARIANT_INNER_OK, 42, 7, 9).await?,
        Results {
            returned_ok: 42,
            returned_err: NONE,
        }
    );
    assert_eq!(
        runner.run(VARIANT_INNER_ERR, 42, 7, 9).await?,
        Results {
            returned_ok: NONE,
            returned_err: 7,
        }
    );
    assert_eq!(
        runner.run(VARIANT_OUTER_ERR, 42, 7, 9).await?,
        Results {
            returned_ok: NONE,
            returned_err: 9,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
