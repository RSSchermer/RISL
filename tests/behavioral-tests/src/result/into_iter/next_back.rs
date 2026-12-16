#![cfg(feature = "test_result_into_iter_next_back")]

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
    front: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        IS_OK: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        ERROR: u32 as Uniform<u32>,
        PRECONSUME: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let result = if *IS_OK != 0 { Ok(*VALUE) } else { Err(*ERROR) };
        let mut iter = result.into_iter();

        if *PRECONSUME != 0 {
            iter.next();
        }

        let first = iter.next_back().unwrap_or(NONE);
        let second = iter.next_back().unwrap_or(NONE);
        let front = iter.next().unwrap_or(NONE);

        unsafe {
            *RESULT.as_mut_unchecked() = Results { first, second, front };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 42, 7, 0).await?,
        Results {
            first: 42,
            second: NONE,
            front: NONE
        }
    );
    assert_eq!(
        runner.run(1, 42, 7, 1).await?,
        Results {
            first: NONE,
            second: NONE,
            front: NONE
        }
    );
    assert_eq!(
        runner.run(0, 42, 7, 0).await?,
        Results {
            first: NONE,
            second: NONE,
            front: NONE
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
