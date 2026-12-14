#![cfg(feature = "test_option_map")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[gpu]
struct Wrapper(u32);

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    mapped: u32,
    calls: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        HAS_VALUE: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        DELTA: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let option = if *HAS_VALUE != 0 {
            Some(*VALUE)
        } else {
            None
        };

        let mut calls = 0;

        let mapped_option = option.map(|value| {
            calls += 1;

            Wrapper(value + *DELTA)
        });

        let mapped = match mapped_option {
            Some(Wrapper(value)) => value,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { mapped, calls };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(0, 7, 5).await?,
        Results {
            mapped: NONE,
            calls: 0,
        }
    );
    assert_eq!(
        runner.run(1, 42, 5).await?,
        Results {
            mapped: 47,
            calls: 1,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
