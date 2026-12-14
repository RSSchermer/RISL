#![cfg(feature = "test_option_transpose")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    is_ok: u32,
    value: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        VARIANT: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        ERROR_VALUE: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let option = match *VARIANT {
            0 => None,
            1 => Some(Ok(*VALUE)),
            _ => Some(Err(*ERROR_VALUE)),
        };

        let result = match option.transpose() {
            Ok(Some(value)) => Results { is_ok: 1, value },
            Ok(None) => Results { is_ok: 1, value: NONE },
            Err(value) => Results { is_ok: 0, value },
        };

        unsafe {
            *RESULT.as_mut_unchecked() = result;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 42, 7).await?,
        Results {
            is_ok: 1,
            value: 42
        }
    );
    assert_eq!(runner.run(2, 42, 7).await?, Results { is_ok: 0, value: 7 });
    assert_eq!(
        runner.run(0, 42, 7).await?,
        Results {
            is_ok: 1,
            value: NONE
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
