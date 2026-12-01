#![cfg(feature = "test_iter_adapters_take_size_hint")]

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
    next_value: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        A: [u32] as Storage<[u32]>,
        TAKE: u32 as Uniform<u32>,
        FRONT: u32 as Uniform<u32>,
        BACK: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut iter = A.iter().copied().take(*TAKE as usize);

        let mut i = 0;

        while i < *FRONT {
            iter.next();
            i += 1;
        }

        i = 0;

        while i < *BACK {
            iter.next_back();
            i += 1;
        }

        let (lower_bound, upper_bound) = iter.size_hint();
        let next_value = iter.next().unwrap_or(NONE);

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                lower_bound: lower_bound as u32,
                upper_bound: upper_bound.unwrap_or(NONE as usize) as u32,
                next_value,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3, 4];

    // Both bounds are capped at the number of taken items.
    assert_eq!(
        runner.run(a, 2, 0, 0).await?,
        Results {
            lower_bound: 2,
            upper_bound: 2,
            next_value: 1
        }
    );
    // If the number of taken items is larger than the source bounds, reports the source bounds.
    assert_eq!(
        runner.run(a, 6, 0, 0).await?,
        Results {
            lower_bound: 4,
            upper_bound: 4,
            next_value: 1
        }
    );
    // Front consumption decreases both the lower and upper bound.
    assert_eq!(
        runner.run(a, 2, 1, 0).await?,
        Results {
            lower_bound: 1,
            upper_bound: 1,
            next_value: 2
        }
    );
    // Back consumption decreases both the lower and upper bound.
    assert_eq!(
        runner.run(a, 2, 0, 1).await?,
        Results {
            lower_bound: 1,
            upper_bound: 1,
            next_value: 1
        }
    );
    // Taking zero items results on both bounds being zero.
    assert_eq!(
        runner.run(a, 0, 0, 0).await?,
        Results {
            lower_bound: 0,
            upper_bound: 0,
            next_value: NONE
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
