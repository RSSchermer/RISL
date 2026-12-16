#![cfg(feature = "test_result_iter_size_hint")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    lower_bound: u32,
    upper_bound: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        IS_OK: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        FRONT: u32 as Uniform<u32>,
        BACK: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let result = if *IS_OK != 0 {
            Ok(*VALUE)
        } else {
            Err(7u32)
        };

        let mut iter = result.iter();

        if *FRONT != 0 {
            iter.next();
        }

        if *BACK != 0 {
            iter.next_back();
        }

        let (lower_bound, upper_bound) = iter.size_hint();

        let upper_bound = match upper_bound {
            Some(value) => value as u32,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                lower_bound: lower_bound as u32,
                upper_bound,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 42, 0, 0).await?,
        Results {
            lower_bound: 1,
            upper_bound: 1,
        }
    );
    assert_eq!(
        runner.run(0, 42, 0, 0).await?,
        Results {
            lower_bound: 0,
            upper_bound: 0,
        }
    );
    assert_eq!(
        runner.run(1, 42, 1, 0).await?,
        Results {
            lower_bound: 0,
            upper_bound: 0,
        }
    );
    assert_eq!(
        runner.run(1, 42, 0, 1).await?,
        Results {
            lower_bound: 0,
            upper_bound: 0,
        }
    );
    assert_eq!(
        runner.run(1, 42, 1, 1).await?,
        Results {
            lower_bound: 0,
            upper_bound: 0,
        }
    );
    assert_eq!(
        runner.run(0, 42, 1, 0).await?,
        Results {
            lower_bound: 0,
            upper_bound: 0,
        }
    );
    assert_eq!(
        runner.run(0, 42, 0, 1).await?,
        Results {
            lower_bound: 0,
            upper_bound: 0,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
