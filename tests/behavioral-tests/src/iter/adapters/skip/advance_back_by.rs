#![cfg(feature = "test_iter_adapters_skip_advance_back_by")]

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

        let rem = match iter.advance_back_by(*N as usize) {
            Ok(()) => 0,
            Err(n) => n.get() as u32,
        };

        let next_value = match iter.next_back() {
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

    // Skipping one, then advancing back by zero, resumes backward iteration at the final item.
    assert_eq!(
        runner.run(a, 1, 0).await?,
        Results {
            rem: 0,
            next_value: 4,
        }
    );
    // Skipping one, then advancing back by one, resumes backward iteration at the third item.
    assert_eq!(
        runner.run(a, 1, 1).await?,
        Results {
            rem: 0,
            next_value: 3,
        }
    );
    // Advancing back exactly the remaining length exhausts the iterator with 0 remainder.
    assert_eq!(
        runner.run(a, 1, 3).await?,
        Results {
            rem: 0,
            next_value: NONE,
        }
    );
    // Advancing back past the remaining length exhausts the iterator and reports the correct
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
