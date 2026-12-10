#![cfg(feature = "test_iter_iterator_is_sorted_by_key")]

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

        let is_sorted = iter.by_ref().is_sorted_by_key(|value| {
            calls += 1;

            value % 10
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

    // Compares computed keys rather than items, accepting equal neighboring keys.
    assert_eq!(
        runner.run(0, [31, 12, 22, 4]).await?,
        Results {
            is_sorted: 1,
            calls: 4,
            next_item: NONE,
        }
    );

    // Stops at the first decreasing key, leaving later items unconsumed.
    assert_eq!(
        runner.run(0, [31, 13, 22, 4]).await?,
        Results {
            is_sorted: 0,
            calls: 3,
            next_item: 4,
        }
    );

    // A single remaining item is sorted and invokes the key closure once.
    assert_eq!(
        runner.run(3, [31, 13, 22, 4]).await?,
        Results {
            is_sorted: 1,
            calls: 1,
            next_item: NONE,
        }
    );

    // An exhausted iterator is sorted without invoking the key closure.
    assert_eq!(
        runner.run(4, [31, 13, 22, 4]).await?,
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
