#![cfg(feature = "test_option_into_iter_next")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    first: u32,
    second: u32,
    back: u32,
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

        let mut iter = option.into_iter();

        let first = iter.next().unwrap_or(NONE);
        let second = iter.next().unwrap_or(NONE);
        let back = iter.next_back().unwrap_or(NONE);

        unsafe {
            *RESULT.as_mut_unchecked() = Results { first, second, back };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 42).await?,
        Results {
            first: 42,
            second: NONE,
            back: NONE,
        }
    );
    assert_eq!(
        runner.run(0, 7).await?,
        Results {
            first: NONE,
            second: NONE,
            back: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
