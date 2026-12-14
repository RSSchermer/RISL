#![cfg(feature = "test_option_map_or")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    result: u32,
    calls: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        HAS_VALUE: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        DELTA: u32 as Uniform<u32>,
        FALLBACK: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let option = if *HAS_VALUE != 0 {
            Some(*VALUE)
        } else {
            None
        };

        let mut calls = 0;

        let result = option.map_or(*FALLBACK, |value| {
            calls += 1;

            value + *DELTA
        });

        unsafe {
            *RESULT.as_mut_unchecked() = Results { result, calls };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(0, 7, 5, 99).await?,
        Results {
            result: 99,
            calls: 0,
        }
    );
    assert_eq!(
        runner.run(1, 42, 5, 99).await?,
        Results {
            result: 47,
            calls: 1,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
