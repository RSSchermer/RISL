#![cfg(feature = "test_iter_adapters_take_while_size_hint")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    lower_bound: u32,
    upper_bound: u32,
    next_value: u32,
    visited: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        A: [u32] as Storage<[u32]>,
        STOP: u32 as Uniform<u32>,
        PRECONSUME: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut visited = 0;
        let mut iter = A.iter().copied().take_while(|value| {
            visited = visited * 10 + *value;

            *value < *STOP
        });

        let mut i = 0;

        while i < *PRECONSUME {
            iter.next();
            i += 1;
        }

        let (lower_bound, upper_bound) = iter.size_hint();

        let upper_bound = match upper_bound {
            Some(value) => value as u32,
            None => NONE,
        };

        let next_value = match iter.next() {
            Some(value) => value,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                lower_bound: lower_bound as u32,
                upper_bound,
                next_value,
                visited,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3, 1];

    // Take-while is lazy and does not affect the bounds until the next item is consumed.
    assert_eq!(
        runner.run(a, 3, 0).await?,
        Results {
            lower_bound: 0,
            upper_bound: 4,
            next_value: 1,
            visited: 1,
        }
    );
    // Consuming an accepted item reduces the upper bound but cannot establish a lower bound.
    assert_eq!(
        runner.run(a, 3, 1).await?,
        Results {
            lower_bound: 0,
            upper_bound: 3,
            next_value: 2,
            visited: 12,
        }
    );
    // A terminating item makes both bounds zero even though the source still contains an item.
    assert_eq!(
        runner.run(a, 3, 3).await?,
        Results {
            lower_bound: 0,
            upper_bound: 0,
            next_value: NONE,
            visited: 123,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
