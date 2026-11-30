#![cfg(feature = "test_iter_adapters_skip_while_fold")]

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
    },
    result: Results,
    shader: {
        let mut visited = 0;
        let iter = A.iter().copied().skip_while(|value| {
            visited = visited * 10 + *value;

            *value < *STOP
        });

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
    let a: &[u32] = &[1, 2, 3, 1];

    // An immediately false predicate skips nothing and is called only for the first item.
    assert_eq!(
        runner.run(a, 0).await?,
        Results {
            value: 81231,
            visited: 1,
        }
    );
    // If skipping ends at 3, 3 itself and the subsequent item are folded; the skip-while closure
    // is not called for the subsequent item.
    assert_eq!(
        runner.run(a, 3).await?,
        Results {
            value: 831,
            visited: 123,
        }
    );
    // Skipping every item preserves the initial accumulator; the skip-while closure is called for
    // every item.
    assert_eq!(
        runner.run(a, 4).await?,
        Results {
            value: 8,
            visited: 1231,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
