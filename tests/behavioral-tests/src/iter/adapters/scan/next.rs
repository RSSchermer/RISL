#![cfg(feature = "test_iter_adapters_scan_next")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    values: [u32; 5],
    visited: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        A: [u32] as Storage<[u32]>,
        STOP: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut visited = 0;
        let mut iter = A.iter().copied().scan(0u32, |state, value| {
            visited = visited * 10 + value;
            *state += value;

            if value == *STOP {
                None
            } else {
                Some(*state)
            }
        });

        unsafe {
            let result = RESULT.as_mut_unchecked();
            let mut finished = false;

            let mut i = 0;

            while i < 5 {
                // Scan is not fused: pad the output without probing after None.
                *result.values.get_unchecked_mut(i) = if finished {
                    NONE
                } else {
                    match iter.next() {
                        Some(value) => value,
                        None => {
                            finished = true;

                            NONE
                        }
                    }
                };

                i += 1;
            }

            result.visited = visited;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3];

    // Each output includes the state accumulated from all preceding source items.
    assert_eq!(
        runner.run(a, 0).await?,
        Results {
            values: [1, 3, 6, NONE, NONE],
            visited: 123,
        }
    );
    // Returning None for the first item stops without searching for another output.
    assert_eq!(
        runner.run(a, 1).await?,
        Results {
            values: [NONE, NONE, NONE, NONE, NONE],
            visited: 1,
        }
    );
    // A terminating middle item is visited but not returned; the final item is not visited.
    assert_eq!(
        runner.run(a, 2).await?,
        Results {
            values: [1, NONE, NONE, NONE, NONE],
            visited: 12,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
