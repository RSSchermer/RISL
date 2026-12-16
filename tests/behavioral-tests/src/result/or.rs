#![cfg(feature = "test_result_or")]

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
}

test_runner! {
    name: Runner,
    inputs: {
        LEFT_IS_OK: u32 as Uniform<u32>,
        LEFT: u32 as Uniform<u32>,
        RIGHT_IS_OK: u32 as Uniform<u32>,
        RIGHT: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let left = if *LEFT_IS_OK != 0 { Ok(*LEFT) } else { Err(*LEFT) };
        let right = if *RIGHT_IS_OK != 0 { Ok(*RIGHT) } else { Err(*RIGHT) };

        let (returned_ok, returned_err) = match left.or(right) {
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
        runner.run(1, 42, 1, 99).await?,
        Results {
            returned_ok: 42,
            returned_err: NONE,
        }
    );
    assert_eq!(
        runner.run(1, 42, 0, 9).await?,
        Results {
            returned_ok: 42,
            returned_err: NONE,
        }
    );
    assert_eq!(
        runner.run(0, 7, 1, 99).await?,
        Results {
            returned_ok: 99,
            returned_err: NONE,
        }
    );
    assert_eq!(
        runner.run(0, 7, 0, 9).await?,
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
