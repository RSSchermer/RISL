#![cfg(feature = "test_iter_iterator_by_ref")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    taken_sum: u32,
    next_item: u32,
    remaining_sum: u32,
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

        let taken_sum = iter.by_ref().take(2).sum::<u32>();

        let next_item = if let Some(value) = iter.next() {
            value
        } else {
            NONE
        };

        let remaining_sum = iter.sum::<u32>();

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                taken_sum,
                next_item,
                remaining_sum,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Consuming the adapter advances the original iterator without moving it.
    assert_eq!(
        runner.run(0, [10, 20, 30, 40]).await?,
        Results {
            taken_sum: 30,
            next_item: 30,
            remaining_sum: 40,
        }
    );

    // A short remaining suffix is consumed through the borrowed iterator.
    assert_eq!(
        runner.run(3, [10, 20, 30, 40]).await?,
        Results {
            taken_sum: 40,
            next_item: NONE,
            remaining_sum: 0,
        }
    );

    // Borrowing an exhausted iterator leaves it exhausted.
    assert_eq!(
        runner.run(4, [10, 20, 30, 40]).await?,
        Results {
            taken_sum: 0,
            next_item: NONE,
            remaining_sum: 0,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
