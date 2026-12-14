#![cfg(feature = "test_option_and_then")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    returned: u32,
    calls: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        HAS_VALUE: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        OUTPUT_SOME: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let option = if *HAS_VALUE != 0 {
            Some(*VALUE)
        } else {
            None
        };

        let mut calls = 0;

        let result = option.and_then(|value| {
            calls += 1;

            if *OUTPUT_SOME != 0 {
                Some(value + 1)
            } else {
                None
            }
        });

        let returned = match result {
            Some(value) => value,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { returned, calls };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(0, 7, 1).await?,
        Results {
            returned: NONE,
            calls: 0,
        }
    );
    assert_eq!(
        runner.run(1, 42, 1).await?,
        Results {
            returned: 43,
            calls: 1,
        }
    );
    assert_eq!(
        runner.run(1, 42, 0).await?,
        Results {
            returned: NONE,
            calls: 1,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
