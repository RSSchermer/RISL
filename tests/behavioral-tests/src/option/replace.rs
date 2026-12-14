#![cfg(feature = "test_option_replace")]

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
}

test_runner! {
    name: Runner,
    inputs: {
        HAS_VALUE: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        REPLACEMENT: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut option = if *HAS_VALUE != 0 {
            Some(*VALUE)
        } else {
            None
        };

        let old = option.replace(*REPLACEMENT);

        let returned = match old {
            Some(value) => value,
            None => NONE,
        };

        let stored = match option {
            Some(value) => value,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { returned, stored };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(0, 7, 9).await?,
        Results {
            returned: NONE,
            stored: 9,
        }
    );
    assert_eq!(
        runner.run(1, 42, 9).await?,
        Results {
            returned: 42,
            stored: 9,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
