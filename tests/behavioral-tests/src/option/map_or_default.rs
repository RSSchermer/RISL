#![cfg(feature = "test_option_map_or_default")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const DEFAULT: u32 = 17;

#[gpu]
struct Value(u32);

#[gpu]
impl Default for Value {
    fn default() -> Self {
        Value(DEFAULT)
    }
}

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    value: u32,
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

        let value = option.map_or_default(|value| {
            calls += 1;

            Value(value + *DELTA)
        }).0;

        unsafe {
            *RESULT.as_mut_unchecked() = Results { value, calls };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 42, 5).await?,
        Results {
            value: 47,
            calls: 1,
        }
    );
    assert_eq!(
        runner.run(0, 42, 5).await?,
        Results {
            value: DEFAULT,
            calls: 0,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
