#![cfg(feature = "test_iter_iterator_eq_by")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    equal: u32,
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

        let equal = left.by_ref().eq_by(right.by_ref(), |left, right| {
            calls += 1;

            left % 10 == right % 10
        });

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
                equal: equal as u32,
                calls,
                next_left,
                next_right,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Sequences with equal last digits return true and exhaust both iterators.
    assert_eq!(
        runner.run(0, 0, [11, 22, 33, 44], [1, 2, 3, 4]).await?,
        Results {
            equal: 1,
            calls: 4,
            next_left: NONE,
            next_right: NONE,
        }
    );

    // The first unequal last digits return false, leaving later items unconsumed.
    assert_eq!(
        runner.run(0, 0, [11, 22, 39, 44], [1, 3, 20, 4]).await?,
        Results {
            equal: 0,
            calls: 2,
            next_left: 39,
            next_right: 20,
        }
    );

    // The known unequal lengths return false without consuming any further items or invoking
    // the closure, even when one sequence is a strict prefix by last digit of the other.
    assert_eq!(
        runner.run(2, 0, [99, 99, 11, 22], [1, 2, 3, 4]).await?,
        Results {
            equal: 0,
            calls: 0,
            next_left: 11,
            next_right: 1,
        }
    );
    assert_eq!(
        runner.run(0, 2, [11, 22, 33, 44], [99, 99, 1, 2]).await?,
        Results {
            equal: 0,
            calls: 0,
            next_left: 11,
            next_right: 1,
        }
    );

    // Two exhausted iterators are equal without invoking the closure.
    assert_eq!(
        runner.run(4, 4, [11, 22, 33, 44], [5, 6, 7, 8]).await?,
        Results {
            equal: 1,
            calls: 0,
            next_left: NONE,
            next_right: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
