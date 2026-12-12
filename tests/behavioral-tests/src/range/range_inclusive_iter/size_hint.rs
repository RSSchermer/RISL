#![cfg(feature = "test_range_range_inclusive_iter_size_hint")]

use core::range::RangeInclusive;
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
        START: u32 as Uniform<u32>,
        END: u32 as Uniform<u32>,
        PRECONSUME: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut iter = RangeInclusive {
            start: *START,
            last: *END,
        }
        .into_iter();
        
        let mut i = 0;

        while i < *PRECONSUME {
            iter.next();
            i += 1;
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
        runner.run(2, 4, 0).await?,
        Results {
            lower_bound: 3,
            upper_bound: 3,
        }
    );
    assert_eq!(
        runner.run(3, 3, 0).await?,
        Results {
            lower_bound: 1,
            upper_bound: 1,
        }
    );
    assert_eq!(
        runner.run(5, 2, 0).await?,
        Results {
            lower_bound: 0,
            upper_bound: 0,
        }
    );
    assert_eq!(
        runner.run(2, 4, 1).await?,
        Results {
            lower_bound: 2,
            upper_bound: 2,
        }
    );
    assert_eq!(
        runner.run(3, 3, 1).await?,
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
