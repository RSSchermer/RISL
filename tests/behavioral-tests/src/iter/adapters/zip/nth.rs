#![cfg(feature = "test_iter_adapters_zip_nth")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    a_value: u32,
    b_value: u32,
    resumed_a: u32,
    resumed_b: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        A: [u32] as Storage<[u32]>,
        B: [u32] as Storage<[u32]>,
        N: u32 as Uniform<u32>,
        PRECONSUME: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut iter = A.iter().zip(B.iter());

        let mut i = 0;

        while i < *PRECONSUME {
            iter.next();
            i += 1;
        }

        let (a_value, b_value) = match iter.nth(*N as usize) {
            Some((a, b)) => (*a, *b),
            None => (NONE, NONE),
        };

        let (resumed_a, resumed_b) = match iter.next() {
            Some((a, b)) => (*a, *b),
            None => (NONE, NONE),
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                a_value,
                b_value,
                resumed_a,
                resumed_b,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3];
    let b: &[u32] = &[4, 5, 6];

    // Index zero returns the first pair and resuming the iterator returns the second pair.
    assert_eq!(
        runner.run(a, b, 0, 0).await?,
        Results {
            a_value: 1,
            b_value: 4,
            resumed_a: 2,
            resumed_b: 5,
        }
    );
    // Index one returns the second pair and resuming the iterator returns the third pair.
    assert_eq!(
        runner.run(a, b, 1, 0).await?,
        Results {
            a_value: 2,
            b_value: 5,
            resumed_a: 3,
            resumed_b: 6,
        }
    );
    // The index is relative to the remaining pairs after pre-consuming a pair.
    assert_eq!(
        runner.run(a, b, 1, 1).await?,
        Results {
            a_value: 3,
            b_value: 6,
            resumed_a: NONE,
            resumed_b: NONE,
        }
    );
    // An index that identifies the last item in the right iterator, but a middle item in the left
    // iterator, return the correct pair and exhausts the zip.
    assert_eq!(
        runner.run(a, &b[..2], 1, 0).await?,
        Results {
            a_value: 2,
            b_value: 5,
            resumed_a: NONE,
            resumed_b: NONE,
        }
    );
    // An index that would be in bounds for the right iterator, but not for the left iterator,
    // returns None and exhausts the zip.
    assert_eq!(
        runner.run(&a[..2], b, 2, 0).await?,
        Results {
            a_value: NONE,
            b_value: NONE,
            resumed_a: NONE,
            resumed_b: NONE,
        }
    );
    // A maximal index exhausts the zip without wrapping back to the first pair.
    assert_eq!(
        runner.run(a, b, u32::MAX, 0).await?,
        Results {
            a_value: NONE,
            b_value: NONE,
            resumed_a: NONE,
            resumed_b: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
