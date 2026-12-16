#![cfg(feature = "test_iter_iterator_try_collect")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

use crate::iter::iterator::SimpleIter;

const NONE: u32 = u32::MAX;

#[gpu]
struct Collected {
    value: u32,
    len: u32,
}

#[gpu]
impl FromIterator<u32> for Collected {
    fn from_iter<I: IntoIterator<Item = u32>>(iter: I) -> Self {
        let mut result = Collected { value: 0, len: 0 };

        for value in iter {
            result.value = result.value * 10 + value;
            result.len += 1;
        }

        result
    }
}

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    value: u32,
    len: u32,
    calls: u32,
    next: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        VALUES: [u32; 3] as Storage<[u32; 3]>,
        START: u32 as Uniform<u32>,
        NONE_AT: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut source = SimpleIter {
            values: VALUES.clone(),
            index: *START as usize,
        };

        let mut calls = 0;

        let mut iter = source.by_ref().map(|value| {
            let index = calls;

            calls += 1;

            if index == *NONE_AT { None } else { Some(value) }
        });

        let collected = iter.try_collect::<Collected>();

        let (value, len) = match collected {
            Some(collected) => (collected.value, collected.len),
            None => (NONE, NONE),
        };

        let next = source.next().unwrap_or(NONE);

        unsafe {
            *RESULT.as_mut_unchecked() = Results { value, len, calls, next };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let values = [1, 2, 3];

    assert_eq!(
        runner.run(values, 0, NONE).await?,
        Results {
            value: 123,
            len: 3,
            calls: 3,
            next: NONE
        }
    );
    assert_eq!(
        runner.run(values, 0, 1).await?,
        Results {
            value: NONE,
            len: NONE,
            calls: 2,
            next: 3
        }
    );
    assert_eq!(
        runner.run(values, 3, NONE).await?,
        Results {
            value: 0,
            len: 0,
            calls: 0,
            next: NONE
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
