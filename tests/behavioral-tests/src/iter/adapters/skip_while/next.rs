#![cfg(feature = "test_iter_adapters_skip_while_next")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    values: [u32; 6],
    visited: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        A: [u32] as Storage<[u32]>,
        STOP: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut visited = 0;
        let mut iter = A.iter().copied().skip_while(|value| {
            visited = visited * 10 + *value;

            *value < *STOP
        });

        unsafe {
            let result = RESULT.as_mut_unchecked();

            let mut i = 0;

            while i < 6 {
                *result.values.get_unchecked_mut(i) = match iter.next() {
                    Some(value) => value,
                    None => NONE,
                };

                i += 1;
            }

            result.visited = visited;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3, 1];

    // If the skip closure returns false for the first item, every source item is retained and
    // no further calls to the closure are made.
    assert_eq!(
        runner.run(a, 0).await?,
        Results {
            values: [1, 2, 3, 1, NONE, NONE],
            visited: 1,
        }
    );
    // If we stop skipping when the item equals 3, the first item that is equal to 3 is retained,
    // as well as all subsequent items; the closure is not called for the subsequent items.
    assert_eq!(
        runner.run(a, 3).await?,
        Results {
            values: [3, 1, NONE, NONE, NONE, NONE],
            visited: 123,
        }
    );
    // If all items satisfy the predicate, all items are skipped; the closure is called for every
    // item.
    assert_eq!(
        runner.run(a, 4).await?,
        Results {
            values: [NONE, NONE, NONE, NONE, NONE, NONE],
            visited: 1231,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
