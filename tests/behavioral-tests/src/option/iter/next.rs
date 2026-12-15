#![cfg(feature = "test_option_iter_next")]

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
    stored: u32,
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

        let mut iter = option.iter();

        let first = match iter.next() {
            Some(value) => *value,
            None => NONE,
        };

        let second = match iter.next() {
            Some(value) => *value,
            None => NONE,
        };

        let back = match iter.next_back() {
            Some(value) => *value,
            None => NONE,
        };

        let stored = option.unwrap_or(NONE);

        unsafe {
            *RESULT.as_mut_unchecked() = Results { first, second, back, stored };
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
            stored: 42,
        }
    );
    assert_eq!(
        runner.run(0, 7).await?,
        Results {
            first: NONE,
            second: NONE,
            back: NONE,
            stored: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
