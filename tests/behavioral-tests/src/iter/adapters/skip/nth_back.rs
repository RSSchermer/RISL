#![cfg(feature = "test_iter_adapters_skip_nth_back")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    value: u32,
    next_value: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        A: [u32] as Storage<[u32]>,
        SKIP: u32 as Uniform<u32>,
        N: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut iter = A.iter().copied().skip(*SKIP as usize);

        let value = match iter.nth_back(*N as usize) {
            Some(value) => value,
            None => NONE,
        };

        let next_value = match iter.next_back() {
            Some(value) => value,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                value,
                next_value,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3, 4];

    // When zero items are skipped, nth_back(1) returns the second item from the back.
    assert_eq!(
        runner.run(a, 0, 1).await?,
        Results {
            value: 3,
            next_value: 2,
        }
    );
    // After skipping one item, nth_back(0) returns the final item.
    assert_eq!(
        runner.run(a, 1, 0).await?,
        Results {
            value: 4,
            next_value: 3,
        }
    );
    // After skipping one item, nth_back(1) returns the second item from the back.
    assert_eq!(
        runner.run(a, 1, 1).await?,
        Results {
            value: 3,
            next_value: 2,
        }
    );
    // An index greater than the remaining length after skipping, exhausts the iterator.
    assert_eq!(
        runner.run(a, 1, 3).await?,
        Results {
            value: NONE,
            next_value: NONE,
        }
    );
    // If source index that results from the combination of the number of skipped items and the nth
    // item exceeds the GPU's max index, the index does not wrap.
    assert_eq!(
        runner.run(a, 1, u32::MAX).await?,
        Results {
            value: NONE,
            next_value: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
