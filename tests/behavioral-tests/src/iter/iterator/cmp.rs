#![cfg(feature = "test_iter_iterator_cmp")]

use std::cmp::Ordering;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    ordering: i32,
    next_left: u32,
    next_right: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        LEFT_PRECONSUME: u32 as Uniform<u32>,
        RIGHT_PRECONSUME: u32 as Uniform<u32>,
        LEFT: [u32; 4] as Storage<[u32; 4]>,
        RIGHT: [u32; 4] as Storage<[u32; 4]>,
    },
    result: Results,
    shader: {
        let mut left = LEFT.iter().copied();
        let mut right = RIGHT.iter().copied();

        let mut i = 0;

        while i < *LEFT_PRECONSUME {
            left.next();
            i += 1;
        }

        let mut i = 0;

        while i < *RIGHT_PRECONSUME {
            right.next();
            i += 1;
        }

        let ordering = left.by_ref().cmp(right.by_ref()) as i32;

        let next_left = if let Some(value) = left.next() {
            value
        } else {
            NONE
        };

        let next_right = if let Some(value) = right.next() {
            value
        } else {
            NONE
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                ordering,
                next_left,
                next_right,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Equal sequences compare "equal" and exhaust both iterators.
    assert_eq!(
        runner.run(0, 0, [1, 2, 3, 4], [1, 2, 3, 4]).await?,
        Results {
            ordering: Ordering::Equal as i32,
            next_left: NONE,
            next_right: NONE,
        }
    );

    // The first unequal pair determines the ordering, leaving later items unconsumed.
    assert_eq!(
        runner.run(0, 0, [1, 2, 9, 4], [1, 3, 0, 4]).await?,
        Results {
            ordering: Ordering::Less as i32,
            next_left: 9,
            next_right: 0,
        }
    );
    assert_eq!(
        runner.run(0, 0, [1, 4, 0, 4], [1, 3, 9, 4]).await?,
        Results {
            ordering: Ordering::Greater as i32,
            next_left: 0,
            next_right: 9,
        }
    );

    // The left sequence compares "less" when it is a strict prefix of the right sequence. This
    // consumes one additional unmatched item from the right iterator.
    assert_eq!(
        runner.run(2, 0, [9, 9, 1, 2], [1, 2, 3, 4]).await?,
        Results {
            ordering: Ordering::Less as i32,
            next_left: NONE,
            next_right: 4,
        }
    );

    // The left sequence compares "greater" when the right sequence is a strict prefix of the left
    // sequence. This consumes one additional unmatched item from the left iterator.
    assert_eq!(
        runner.run(0, 2, [1, 2, 3, 4], [9, 9, 1, 2]).await?,
        Results {
            ordering: Ordering::Greater as i32,
            next_left: 4,
            next_right: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
