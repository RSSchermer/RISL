#![cfg(feature = "test_iter_adapters_skip_size_hint")]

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
        SKIP: u32 as Uniform<u32>,
        FRONT: u32 as Uniform<u32>,
        BACK: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut iter = A.iter().copied().skip(*SKIP as usize);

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

        let upper_bound = match upper_bound {
            Some(value) => value as u32,
            None => NONE,
        };

        let next_value = match iter.next() {
            Some(value) => value,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                lower_bound: lower_bound as u32,
                upper_bound,
                next_value,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3, 4];

    // When no items are skipped, reproduces the source bounds.
    assert_eq!(
        runner.run(a, 0, 0, 0).await?,
        Results {
            lower_bound: 4,
            upper_bound: 4,
            next_value: 1,
        }
    );
    // When one item is skipped, reduces both the upper and lower bounds by one.
    assert_eq!(
        runner.run(a, 1, 0, 0).await?,
        Results {
            lower_bound: 3,
            upper_bound: 3,
            next_value: 2,
        }
    );
    // Consuming one item from the front after skipping one item, reduces both the upper and lower
    // bounds by two.
    assert_eq!(
        runner.run(a, 1, 1, 0).await?,
        Results {
            lower_bound: 2,
            upper_bound: 2,
            next_value: 3,
        }
    );
    // Consuming one item from the back after skipping one item, reduces both the upper and lower
    // bounds by two.
    assert_eq!(
        runner.run(a, 1, 0, 1).await?,
        Results {
            lower_bound: 2,
            upper_bound: 2,
            next_value: 2,
        }
    );
    // When skipping more items than the source contains, both the upper and lower bound become
    // zero.
    assert_eq!(
        runner.run(a, 6, 0, 0).await?,
        Results {
            lower_bound: 0,
            upper_bound: 0,
            next_value: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
