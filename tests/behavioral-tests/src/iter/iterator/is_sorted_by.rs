#![cfg(feature = "test_iter_iterator_is_sorted_by")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    is_sorted: u32,
    calls: u32,
    next_item: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        PRECONSUME: u32 as Uniform<u32>,
        VALUES: [u32; 4] as Storage<[u32; 4]>,
    },
    result: Results,
    shader: {
        let mut iter = VALUES.iter().copied();
        let mut i = 0;

        while i < *PRECONSUME {
            iter.next();
            i += 1;
        }

        let mut calls = 0;

        let is_sorted = iter.by_ref().is_sorted_by(|left, right| {
            calls += 1;

            left >= right
        });

        let next_item = if let Some(value) = iter.next() {
            value
        } else {
            NONE
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                is_sorted: is_sorted as u32,
                calls,
                next_item,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // The custom comparator considers decreasing items sorted, including equal neighbors.
    assert_eq!(
        runner.run(0, [4, 2, 2, 1]).await?,
        Results {
            is_sorted: 1,
            calls: 3,
            next_item: NONE,
        }
    );

    // Stops at the first increasing pair, leaving later items unconsumed.
    assert_eq!(
        runner.run(0, [4, 2, 3, 1]).await?,
        Results {
            is_sorted: 0,
            calls: 2,
            next_item: 1,
        }
    );

    // A single remaining item is sorted without invoking the comparator.
    assert_eq!(
        runner.run(3, [1, 2, 3, 4]).await?,
        Results {
            is_sorted: 1,
            calls: 0,
            next_item: NONE,
        }
    );

    // An exhausted iterator is sorted without invoking the comparator.
    assert_eq!(
        runner.run(4, [1, 2, 3, 4]).await?,
        Results {
            is_sorted: 1,
            calls: 0,
            next_item: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
