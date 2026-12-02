#![cfg(feature = "test_iter_adapters_zip_size_hint")]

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
    next_a: u32,
    next_b: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        A: [u32] as Storage<[u32]>,
        B: [u32] as Storage<[u32]>,
        FRONT: u32 as Uniform<u32>,
        BACK: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut iter = A.iter().zip(B.iter());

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
        let (next_a, next_b) = match iter.next() {
            Some((a, b)) => (*a, *b),
            None => (NONE, NONE),
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                lower_bound: lower_bound as u32,
                upper_bound: upper_bound.unwrap_or(NONE as usize) as u32,
                next_a,
                next_b,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3];
    let b: &[u32] = &[4, 5, 6];

    // Equal-length slices give exact bounds without consuming a pair.
    assert_eq!(
        runner.run(a, b, 0, 0).await?,
        Results {
            lower_bound: 3,
            upper_bound: 3,
            next_a: 1,
            next_b: 4,
        }
    );
    // A shorter left source limits both bounds.
    assert_eq!(
        runner.run(&a[..2], b, 0, 0).await?,
        Results {
            lower_bound: 2,
            upper_bound: 2,
            next_a: 1,
            next_b: 4,
        }
    );
    // A shorter right source limits both bounds.
    assert_eq!(
        runner.run(a, &b[..2], 0, 0).await?,
        Results {
            lower_bound: 2,
            upper_bound: 2,
            next_a: 1,
            next_b: 4,
        }
    );
    // Front consumption decreases both bounds.
    assert_eq!(
        runner.run(a, b, 1, 0).await?,
        Results {
            lower_bound: 2,
            upper_bound: 2,
            next_a: 2,
            next_b: 5,
        }
    );
    // Back consumption decreases both bounds.
    assert_eq!(
        runner.run(a, b, 0, 1).await?,
        Results {
            lower_bound: 2,
            upper_bound: 2,
            next_a: 1,
            next_b: 4,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
