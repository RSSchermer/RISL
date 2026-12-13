#![cfg(feature = "test_array_into_iter_as_mut_slice")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    values: [u32; 4],
    len: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        VALUES: [u32; 4] as Storage<[u32; 4]>,
        FRONT: u32 as Uniform<u32>,
        BACK: u32 as Uniform<u32>,
        DELTA: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut iter = IntoIterator::into_iter(*VALUES.as_ref());

        for _ in 0..*FRONT {
            iter.next();
        }

        for _ in 0..*BACK {
            iter.next_back();
        }

        let slice = iter.as_mut_slice();
        let len = slice.len() as u32;

        for value in slice.iter_mut() {
            *value += *DELTA;
        }

        let mut values = [NONE; 4];
        let mut i = 0;

        for value in iter {
            unsafe {
                *values.get_unchecked_mut(i) = value;
            }

            i += 1;
        }

        unsafe {
            *RESULT.as_mut_unchecked() = Results { values, len };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let values = [10, 20, 30, 40];

    assert_eq!(
        runner.run(values, 0, 0, 1).await?,
        Results {
            values: [11, 21, 31, 41],
            len: 4,
        }
    );
    assert_eq!(
        runner.run(values, 1, 1, 7).await?,
        Results {
            values: [27, 37, NONE, NONE],
            len: 2,
        }
    );
    assert_eq!(
        runner.run(values, 2, 2, 9).await?,
        Results {
            values: [NONE; 4],
            len: 0,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
