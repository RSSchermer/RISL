#![cfg(feature = "test_option_take_if")]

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
    stored: u32,
    calls: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        HAS_VALUE: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        DELTA: u32 as Uniform<u32>,
        THRESHOLD: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut option = if *HAS_VALUE != 0 {
            Some(*VALUE)
        } else {
            None
        };

        let mut calls = 0;

        let taken = option.take_if(|value| {
            calls += 1;

            *value += *DELTA;

            *value >= *THRESHOLD
        });

        let returned = match taken {
            Some(value) => value,
            None => NONE,
        };

        let stored = match option {
            Some(value) => value,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { returned, stored, calls };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(0, 7, 5, 10).await?,
        Results {
            returned: NONE,
            stored: NONE,
            calls: 0,
        }
    );
    assert_eq!(
        runner.run(1, 3, 5, 10).await?,
        Results {
            returned: NONE,
            stored: 8,
            calls: 1,
        }
    );
    assert_eq!(
        runner.run(1, 7, 5, 10).await?,
        Results {
            returned: 12,
            stored: NONE,
            calls: 1,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
