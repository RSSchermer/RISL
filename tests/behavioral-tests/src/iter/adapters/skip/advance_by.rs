#![cfg(feature = "test_iter_adapters_skip_advance_by")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    rem: u32,
    next_value: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        A: [u32] as Storage<[u32]>,
        SKIP: u32 as Uniform<u32>,
        N: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut iter = A.iter().copied().skip(*SKIP as usize);

        let rem = match iter.advance_by(*N as usize) {
            Ok(()) => 0,
            Err(n) => n.get() as u32,
        };

        let next_value = match iter.next() {
            Some(value) => value,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                rem,
                next_value,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3, 4];

    // Skipping one, then advancing by zero, resumes at the second item.
    assert_eq!(
        runner.run(a, 1, 0).await?,
        Results {
            rem: 0,
            next_value: 2,
        }
    );
    // Skipping one, then advancing by one, resumes at the third item.
    assert_eq!(
        runner.run(a, 1, 1).await?,
        Results {
            rem: 0,
            next_value: 3,
        }
    );
    // Advancing exactly the remaining length exhausts the iterator with 0 remainder.
    assert_eq!(
        runner.run(a, 1, 3).await?,
        Results {
            rem: 0,
            next_value: NONE,
        }
    );
    // Advancing exactly past remaining length exhausts the iterator and report the correct
    // remainder.
    assert_eq!(
        runner.run(a, 1, 5).await?,
        Results {
            rem: 2,
            next_value: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
