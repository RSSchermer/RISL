#![cfg(feature = "test_iter_adapters_take_advance_back_by")]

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
        TAKE: u32 as Uniform<u32>,
        N: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut iter = A.iter().copied().take(*TAKE as usize);

        let rem = match iter.advance_back_by(*N as usize) {
            Ok(()) => 0,
            Err(n) => n.get() as u32,
        };

        let next_value = iter.next_back().unwrap_or(NONE);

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

    // Advancing by zero resumes the iterator at the last taken item.
    assert_eq!(
        runner.run(a, 2, 0).await?,
        Results {
            rem: 0,
            next_value: 2
        }
    );
    // Advancing by fewer than the taken number of items produces the nth item from the back.
    assert_eq!(
        runner.run(a, 2, 1).await?,
        Results {
            rem: 0,
            next_value: 1
        }
    );
    // Advancing exactly the taken number of items exhausts the iterator without a remainder.
    assert_eq!(
        runner.run(a, 2, 2).await?,
        Results {
            rem: 0,
            next_value: NONE
        }
    );
    // Advancing past the taken number of items exhausts the iterator with the correct remainder.
    assert_eq!(
        runner.run(a, 2, 4).await?,
        Results {
            rem: 2,
            next_value: NONE
        }
    );
    // When taking more items than the source contains, advancing past the source length exhausts
    // the iterator with the correct remainder.
    assert_eq!(
        runner.run(a, 6, 6).await?,
        Results {
            rem: 2,
            next_value: NONE
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
