#![cfg(feature = "test_option_unzip")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    left: u32,
    right: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        HAS_VALUE: u32 as Uniform<u32>,
        LEFT: u32 as Uniform<u32>,
        RIGHT: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let option = if *HAS_VALUE != 0 { Some((*LEFT, *RIGHT)) } else { None };
        let (left, right) = option.unzip();

        let left = match left {
            Some(value) => value,
            None => NONE,
        };

        let right = match right {
            Some(value) => value,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { left, right };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(1, 2, 7).await?, Results { left: 2, right: 7 });
    assert_eq!(
        runner.run(0, 2, 7).await?,
        Results {
            left: NONE,
            right: NONE
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
