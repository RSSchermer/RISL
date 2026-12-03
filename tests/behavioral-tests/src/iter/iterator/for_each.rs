#![cfg(feature = "test_iter_iterator_for_each")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

use crate::iter::iterator::SimpleIter;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    visited: u32,
    calls: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
        VALUES: [u32; 4] as Storage<[u32; 4]>,
    },
    result: Results,
    shader: {
        let iter = SimpleIter {
            values: VALUES.clone(),
            index: *START as usize,
        };
        let mut visited = 9;
        let mut calls = 0;

        iter.for_each(|value| {
            visited = visited * 10 + value;
            calls += 1;
        });

        unsafe {
            *RESULT.as_mut_unchecked() = Results { visited, calls };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let values = [1, 2, 3, 4];

    // Visit every item exactly once in forward order, preserving closure state.
    assert_eq!(
        runner.run(0, values).await?,
        Results {
            visited: 91234,
            calls: 4,
        }
    );
    // Starting partway through visits only the remaining items.
    assert_eq!(
        runner.run(2, values).await?,
        Results {
            visited: 934,
            calls: 2,
        }
    );
    // A single remaining item invokes the closure once.
    assert_eq!(
        runner.run(3, values).await?,
        Results {
            visited: 94,
            calls: 1,
        }
    );
    // An exhausted iterator does not invoke the closure.
    assert_eq!(
        runner.run(4, values).await?,
        Results {
            visited: 9,
            calls: 0,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
