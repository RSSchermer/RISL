#![cfg(feature = "test_option_zip")]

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
        HAS_LEFT: u32 as Uniform<u32>,
        LEFT: u32 as Uniform<u32>,
        HAS_RIGHT: u32 as Uniform<u32>,
        RIGHT: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let left = if *HAS_LEFT != 0 { Some(*LEFT) } else { None };
        let right = if *HAS_RIGHT != 0 { Some(*RIGHT) } else { None };

        let result = match left.zip(right) {
            Some((left, right)) => Results { left, right },
            None => Results { left: NONE, right: NONE },
        };

        unsafe {
            *RESULT.as_mut_unchecked() = result;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(1, 2, 1, 7).await?, Results { left: 2, right: 7 });
    assert_eq!(
        runner.run(1, 2, 0, 7).await?,
        Results {
            left: NONE,
            right: NONE
        }
    );
    assert_eq!(
        runner.run(0, 2, 1, 7).await?,
        Results {
            left: NONE,
            right: NONE
        }
    );
    assert_eq!(
        runner.run(0, 2, 0, 7).await?,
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
