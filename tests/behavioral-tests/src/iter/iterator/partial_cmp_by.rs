#![cfg(feature = "test_iter_iterator_partial_cmp_by")]

use std::cmp::Ordering;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: f32 = f32::MAX;
const UNORDERED: i32 = i32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    ordering: i32,
    calls: u32,
    next_left: f32,
    next_right: f32,
}

test_runner! {
    name: Runner,
    inputs: {
        LEFT_PRECONSUME: u32 as Uniform<u32>,
        RIGHT_PRECONSUME: u32 as Uniform<u32>,
        LEFT: [f32; 4] as Storage<[f32; 4]>,
        RIGHT: [f32; 4] as Storage<[f32; 4]>,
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

        let ordering = match left.by_ref().partial_cmp_by(right.by_ref(), |left, right| {
            calls += 1;

            right.partial_cmp(&left)
        }) {
            Some(ordering) => ordering as i32,
            None => UNORDERED,
        };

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

    // Equal sequences compare "equal" and exhaust both iterators.
    assert_eq!(
        runner
            .run(0, 0, [1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])
            .await?,
        Results {
            ordering: Ordering::Equal as i32,
            calls: 4,
            next_left: NONE,
            next_right: NONE,
        }
    );

    // The comparator reverses the first unequal pair's ordering without reaching a later NaN.
    assert_eq!(
        runner
            .run(0, 0, [1.0, 4.0, 0.0, f32::NAN], [1.0, 3.0, 9.0, 4.0])
            .await?,
        Results {
            ordering: Ordering::Less as i32,
            calls: 2,
            next_left: 0.0,
            next_right: 9.0,
        }
    );
    assert_eq!(
        runner
            .run(0, 0, [1.0, 2.0, 9.0, 4.0], [1.0, 3.0, 0.0, 4.0])
            .await?,
        Results {
            ordering: Ordering::Greater as i32,
            calls: 2,
            next_left: 9.0,
            next_right: 0.0,
        }
    );

    // An unordered pair returns None, leaving later items unconsumed.
    assert_eq!(
        runner
            .run(0, 0, [1.0, f32::NAN, 9.0, 4.0], [1.0, 3.0, 0.0, 4.0])
            .await?,
        Results {
            ordering: UNORDERED,
            calls: 2,
            next_left: 9.0,
            next_right: 0.0,
        }
    );

    // A left strict prefix compares "less", consuming one unmatched right item without invoking the
    // comparator for it.
    assert_eq!(
        runner
            .run(2, 0, [9.0, 9.0, 1.0, 2.0], [1.0, 2.0, 3.0, 4.0])
            .await?,
        Results {
            ordering: Ordering::Less as i32,
            calls: 2,
            next_left: NONE,
            next_right: 4.0,
        }
    );

    // A right strict prefix compares "greater", consuming one unmatched left item without invoking
    // the comparator for it.
    assert_eq!(
        runner
            .run(0, 2, [1.0, 2.0, 3.0, 4.0], [9.0, 9.0, 1.0, 2.0])
            .await?,
        Results {
            ordering: Ordering::Greater as i32,
            calls: 2,
            next_left: 4.0,
            next_right: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
