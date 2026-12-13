#![cfg(feature = "test_array_into_iter_advance_back_by")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    remainder: u32,
    next: u32,
    next_back: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        VALUES: [u32; 4] as Storage<[u32; 4]>,
        N: u32 as Uniform<u32>,
        PRECONSUME: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut iter = IntoIterator::into_iter(*VALUES.as_ref());

        let mut i = 0;

        while i < *PRECONSUME {
            iter.next();
            i += 1;
        }

        let remainder = match iter.advance_back_by(*N as usize) {
            Ok(()) => 0,
            Err(n) => n.get() as u32,
        };

        let next = match iter.next() {
            Some(value) => value,
            None => NONE,
        };

        let next_back = match iter.next_back() {
            Some(value) => value,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                remainder,
                next,
                next_back,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let values = [1, 2, 3, 4];

    assert_eq!(
        runner.run(values, 0, 0).await?,
        Results {
            remainder: 0,
            next: 1,
            next_back: 4,
        }
    );
    assert_eq!(
        runner.run(values, 1, 1).await?,
        Results {
            remainder: 0,
            next: 2,
            next_back: 3,
        }
    );
    assert_eq!(
        runner.run(values, 4, 0).await?,
        Results {
            remainder: 0,
            next: NONE,
            next_back: NONE,
        }
    );
    assert_eq!(
        runner.run(values, 6, 0).await?,
        Results {
            remainder: 2,
            next: NONE,
            next_back: NONE,
        }
    );
    assert_eq!(
        runner.run(values, 2, 4).await?,
        Results {
            remainder: 2,
            next: NONE,
            next_back: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
