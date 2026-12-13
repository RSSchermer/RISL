#![cfg(feature = "test_array_into_iter_size_hint")]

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
        VALUES: [u32; 4] as Storage<[u32; 4]>,
        FRONT: u32 as Uniform<u32>,
        BACK: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut iter = IntoIterator::into_iter(*VALUES.as_ref());

        for _ in 0..*FRONT {
            iter.next();
        }

        for _ in 0..*BACK {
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
    let values = [10, 20, 30, 40];

    assert_eq!(
        runner.run(values, 0, 0).await?,
        Results {
            lower_bound: 4,
            upper_bound: 4,
        }
    );
    assert_eq!(
        runner.run(values, 1, 1).await?,
        Results {
            lower_bound: 2,
            upper_bound: 2,
        }
    );
    assert_eq!(
        runner.run(values, 2, 2).await?,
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
