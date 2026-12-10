#![cfg(feature = "test_iter_iterator_cmp_by")]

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
    calls: u32,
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

        let mut calls = 0;

        let ordering = left.by_ref().cmp_by(right.by_ref(), |left, right| {
            calls += 1;

            (left % 10).cmp(&(right % 10))
        }) as i32;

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
                calls,
                next_left,
                next_right,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Sequences with equal last digits compare "equal" and exhaust both iterators.
    assert_eq!(
        runner.run(0, 0, [11, 22, 33, 44], [1, 2, 3, 4]).await?,
        Results {
            ordering: Ordering::Equal as i32,
            calls: 4,
            next_left: NONE,
            next_right: NONE,
        }
    );

    // The first unequal last digits determine the ordering, leaving later items unconsumed.
    assert_eq!(
        runner.run(0, 0, [11, 22, 39, 44], [1, 3, 20, 4]).await?,
        Results {
            ordering: Ordering::Less as i32,
            calls: 2,
            next_left: 39,
            next_right: 20,
        }
    );
    assert_eq!(
        runner.run(0, 0, [11, 24, 30, 44], [1, 3, 29, 4]).await?,
        Results {
            ordering: Ordering::Greater as i32,
            calls: 2,
            next_left: 30,
            next_right: 29,
        }
    );

    // A strict prefix by last digit compares "less", consuming one unmatched right item without
    // invoking the closure.
    assert_eq!(
        runner.run(2, 0, [99, 99, 11, 22], [1, 2, 3, 4]).await?,
        Results {
            ordering: Ordering::Less as i32,
            calls: 2,
            next_left: NONE,
            next_right: 4,
        }
    );

    // A right strict prefix compares "greater", consuming one unmatched left item without invoking
    // the closure.
    assert_eq!(
        runner.run(0, 2, [11, 22, 33, 44], [99, 99, 1, 2]).await?,
        Results {
            ordering: Ordering::Greater as i32,
            calls: 2,
            next_left: 44,
            next_right: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
