#![cfg(feature = "test_option_or_else")]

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
        HAS_FALLBACK: u32 as Uniform<u32>,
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

        let result = option.or_else(|| {
            calls += 1;

            if *HAS_FALLBACK != 0 {
                Some(*FALLBACK)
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
        runner.run(1, 42, 1, 99).await?,
        Results {
            returned: 42,
            calls: 0,
        }
    );
    assert_eq!(
        runner.run(0, 42, 1, 99).await?,
        Results {
            returned: 99,
            calls: 1,
        }
    );
    assert_eq!(
        runner.run(0, 42, 0, 99).await?,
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
