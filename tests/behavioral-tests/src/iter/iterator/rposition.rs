#![cfg(feature = "test_iter_iterator_rposition")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    position: u32,
    visited: u32,
    next_item: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
        VALUES: [u32; 5] as Storage<[u32; 5]>,
    },
    result: Results,
    shader: {
        let mut iter = VALUES.iter();

        for _ in 0..*START {
            iter.next();
        }

        let mut visited = 9;

        let position = iter.rposition(|value| {
            visited = visited * 10 + *value;

            *value % 2 == 0
        });

        let position = if let Some(index) = position {
            index as u32
        } else {
            NONE
        };

        let next_item = if let Some(value) = iter.next_back() {
            *value
        } else {
            NONE
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                position,
                visited,
                next_item,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Returns None and visits every item in reverse order when no item matches.
    assert_eq!(
        runner.run(0, [1, 3, 5, 7, 9]).await?,
        Results {
            position: NONE,
            visited: 997531,
            next_item: NONE,
        }
    );

    // Returns the rightmost match's forward position relative to the remaining iterator.
    // The match is consumed; resuming from the back produces the preceding item.
    assert_eq!(
        runner.run(1, [2, 2, 1, 4, 3]).await?,
        Results {
            position: 2,
            visited: 934,
            next_item: 1,
        }
    );

    // An exhausted iterator returns None without invoking the predicate.
    assert_eq!(
        runner.run(5, [1, 2, 3, 4, 5]).await?,
        Results {
            position: NONE,
            visited: 9,
            next_item: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
