#![cfg(feature = "test_result_map_or_else")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    result: u32,
    map_calls: u32,
    default_calls: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        IS_OK: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        ERROR: u32 as Uniform<u32>,
        FALLBACK: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let result = if *IS_OK != 0 {
            Ok(*VALUE)
        } else {
            Err(*ERROR)
        };

        let mut default_calls = 0;
        let mut map_calls = 0;

        let result = result.map_or_else(
            |error| {
                default_calls += 1;

                error + *FALLBACK
            },
            |value| {
                map_calls += 1;

                value + 1
            },
        );

        unsafe {
            *RESULT.as_mut_unchecked() = Results { result, map_calls, default_calls };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 42, 7, 99).await?,
        Results {
            result: 43,
            map_calls: 1,
            default_calls: 0,
        }
    );
    assert_eq!(
        runner.run(0, 42, 7, 99).await?,
        Results {
            result: 106,
            map_calls: 0,
            default_calls: 1,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
