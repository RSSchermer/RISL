#![cfg(feature = "test_option_is_none_or")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    is_none_or: u32,
    calls: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        HAS_VALUE: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        THRESHOLD: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let option = if *HAS_VALUE != 0 {
            Some(*VALUE)
        } else {
            None
        };

        let mut calls = 0;
        let is_none_or = option.is_none_or(|value| {
            calls += 1;

            value > *THRESHOLD
        }) as u32;

        unsafe {
            *RESULT.as_mut_unchecked() = Results { is_none_or, calls };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 7, 5).await?,
        Results {
            is_none_or: 1,
            calls: 1,
        }
    );
    assert_eq!(
        runner.run(1, 3, 5).await?,
        Results {
            is_none_or: 0,
            calls: 1,
        }
    );
    assert_eq!(
        runner.run(0, 7, 5).await?,
        Results {
            is_none_or: 1,
            calls: 0,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
