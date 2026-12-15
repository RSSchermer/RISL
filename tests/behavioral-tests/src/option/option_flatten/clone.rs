#![cfg(feature = "test_option_option_flatten_clone")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    original_first: u32,
    cloned_back: u32,
    original_second: u32,
    cloned_first: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        HAS_VALUE: u32 as Uniform<u32>,
        START: u32 as Uniform<u32>,
        END: u32 as Uniform<u32>,
        PRECONSUME: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let option = if *HAS_VALUE != 0 {
            Some(*START..*END)
        } else {
            None
        };

        let mut iter = option.into_flat_iter();

        for _ in 0..*PRECONSUME {
            iter.next();
            iter.next_back();
        }

        let mut cloned_iter = iter.clone();

        let original_first = iter.next().unwrap_or(NONE);
        let cloned_back = cloned_iter.next_back().unwrap_or(NONE);
        let original_second = iter.next().unwrap_or(NONE);
        let cloned_first = cloned_iter.next().unwrap_or(NONE);

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                original_first,
                cloned_back,
                original_second,
                cloned_first,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 2, 6, 0).await?,
        Results {
            original_first: 2,
            cloned_back: 5,
            original_second: 3,
            cloned_first: 2,
        }
    );
    assert_eq!(
        runner.run(1, 2, 6, 1).await?,
        Results {
            original_first: 3,
            cloned_back: 4,
            original_second: 4,
            cloned_first: 3,
        }
    );
    assert_eq!(
        runner.run(1, 2, 6, 2).await?,
        Results {
            original_first: NONE,
            cloned_back: NONE,
            original_second: NONE,
            cloned_first: NONE,
        }
    );
    assert_eq!(
        runner.run(1, 3, 3, 0).await?,
        Results {
            original_first: NONE,
            cloned_back: NONE,
            original_second: NONE,
            cloned_first: NONE,
        }
    );
    assert_eq!(
        runner.run(0, 2, 6, 0).await?,
        Results {
            original_first: NONE,
            cloned_back: NONE,
            original_second: NONE,
            cloned_first: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
