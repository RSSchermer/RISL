#![cfg(feature = "test_iter_adapters_scan_fold")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    value: u32,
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
        let mut iter = A.iter().copied().scan(0u32, |state, value| {
            visited = visited * 10 + value;
            *state += value;

            if value == *STOP {
                None
            } else {
                Some(*state)
            }
        });

        let mut i = 0;

        while i < *PRECONSUME {
            iter.next();
            i += 1;
        }

        let value = iter.fold(8, |acc, value| acc * 10 + value);

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                value,
                visited,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3];

    // The scan closure mutates its state, yielding cumulative values 1, 3, 6 in fold order.
    assert_eq!(
        runner.run(a, 0, 0).await?,
        Results {
            value: 8136,
            visited: 123,
        }
    );
    // The terminating first input is visited but excluded, preserving the initial accumulator.
    assert_eq!(
        runner.run(a, 1, 0).await?,
        Results {
            value: 8,
            visited: 1,
        }
    );
    // The terminating second input is visited but excluded; only the first scan value is folded.
    assert_eq!(
        runner.run(a, 2, 0).await?,
        Results {
            value: 81,
            visited: 12,
        }
    );
    // Preconsumption retains internal scan state, leaving cumulative values 3 and 6 for fold.
    assert_eq!(
        runner.run(a, 0, 1).await?,
        Results {
            value: 836,
            visited: 123,
        }
    );
    // An exhausted iterator makes no further closure calls and preserves the initial accumulator.
    assert_eq!(
        runner.run(a, 0, 3).await?,
        Results {
            value: 8,
            visited: 123,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
