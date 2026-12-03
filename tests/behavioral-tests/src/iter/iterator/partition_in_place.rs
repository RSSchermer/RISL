#![cfg(feature = "test_iter_iterator_partition_in_place")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    values: [u32; 6],
    true_count: u32,
    calls: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
        END: u32 as Uniform<u32>,
        VALUES: [u32; 6] as StorageMut<[u32; 6]>,
    },
    result: Results,
    shader: {
        unsafe {
            let values = VALUES.as_mut_unchecked();
            let slice = values.get_unchecked_mut((*START as usize)..(*END as usize));

            let mut calls = 0;

            let true_count = slice.iter_mut().partition_in_place(|value| {
                calls += 1;

                *value % 2 == 0
            });

            let result = RESULT.as_mut_unchecked();

            result.values = *values;
            result.true_count = true_count as u32;
            result.calls = calls;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Note that Iterator::partition_in_place does not specify an order for the items in each
    // partition, so we sort the results here to produce a consistent order.

    // Partition mixed items, preserving every value and calling the predicate once per item.
    let mut result = runner.run(0, 6, [1, 2, 3, 4, 5, 6]).await?;
    result.values[..3].sort_unstable();
    result.values[3..].sort_unstable();
    assert_eq!(
        result,
        Results {
            values: [2, 4, 6, 1, 3, 5],
            true_count: 3,
            calls: 6,
        }
    );

    // Already partitioned items remain partitioned.
    let mut result = runner.run(0, 6, [2, 4, 6, 1, 3, 5]).await?;
    result.values[..3].sort_unstable();
    result.values[3..].sort_unstable();
    assert_eq!(
        result,
        Results {
            values: [2, 4, 6, 1, 3, 5],
            true_count: 3,
            calls: 6,
        }
    );

    // A subrange preserves duplicate items and leaves neighboring values untouched.
    let mut result = runner.run(1, 5, [8, 1, 4, 1, 2, 7]).await?;
    result.values[1..3].sort_unstable();
    result.values[3..5].sort_unstable();
    assert_eq!(
        result,
        Results {
            values: [8, 2, 4, 1, 1, 7],
            true_count: 2,
            calls: 4,
        }
    );

    // An odd-length range handles the item where the forward and backward searches meet.
    let mut result = runner.run(1, 4, [9, 1, 2, 4, 3, 8]).await?;
    result.values[1..3].sort_unstable();
    assert_eq!(
        result,
        Results {
            values: [9, 2, 4, 1, 3, 8],
            true_count: 2,
            calls: 3,
        }
    );

    // Partitioning a size one subrange containing a matching item is counted without changing any
    // values.
    assert_eq!(
        runner.run(1, 2, [1, 2, 3, 4, 5, 6]).await?,
        Results {
            values: [1, 2, 3, 4, 5, 6],
            true_count: 1,
            calls: 1,
        }
    );

    // Partitioning a size one subrange containing a non-matching item is not counted and does not
    // change any values.
    assert_eq!(
        runner.run(2, 3, [1, 2, 3, 4, 5, 6]).await?,
        Results {
            values: [1, 2, 3, 4, 5, 6],
            true_count: 0,
            calls: 1,
        }
    );

    // An empty subrange returns a true_count of zero without calling the predicate or changing any
    // values.
    assert_eq!(
        runner.run(2, 2, [1, 2, 3, 4, 5, 6]).await?,
        Results {
            values: [1, 2, 3, 4, 5, 6],
            true_count: 0,
            calls: 0,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
