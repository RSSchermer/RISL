#![cfg(feature = "test_option_inspect")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    observed: u32,
    calls: u32,
    returned: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        HAS_VALUE: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let option = if *HAS_VALUE != 0 {
            Some(*VALUE)
        } else {
            None
        };

        let mut observed = NONE;
        let mut calls = 0;

        let inspected = option.inspect(|value| {
            calls += 1;
            observed = *value;
        });

        let returned = match inspected {
            Some(value) => value,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { observed, calls, returned };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(0, 7).await?,
        Results {
            observed: NONE,
            calls: 0,
            returned: NONE,
        }
    );
    assert_eq!(
        runner.run(1, 42).await?,
        Results {
            observed: 42,
            calls: 1,
            returned: 42,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
