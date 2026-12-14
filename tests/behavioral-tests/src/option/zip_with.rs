#![cfg(feature = "test_option_zip_with")]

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
        HAS_LEFT: u32 as Uniform<u32>,
        LEFT: u32 as Uniform<u32>,
        HAS_RIGHT: u32 as Uniform<u32>,
        RIGHT: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let left = if *HAS_LEFT != 0 {
            Some(*LEFT)
        } else {
            None
        };

        let right = if *HAS_RIGHT != 0 {
            Some(*RIGHT)
        } else {
            None
        };

        let mut calls = 0;

        let result = left.zip_with(right, |l, r| {
            calls += 1;

            l * 10 + r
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
        runner.run(0, 3, 0, 4).await?,
        Results {
            returned: NONE,
            calls: 0,
        }
    );
    assert_eq!(
        runner.run(1, 3, 0, 4).await?,
        Results {
            returned: NONE,
            calls: 0,
        }
    );
    assert_eq!(
        runner.run(0, 3, 1, 4).await?,
        Results {
            returned: NONE,
            calls: 0,
        }
    );
    assert_eq!(
        runner.run(1, 3, 1, 4).await?,
        Results {
            returned: 34,
            calls: 1,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
