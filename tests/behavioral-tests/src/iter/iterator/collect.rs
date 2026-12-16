#![cfg(feature = "test_iter_iterator_collect")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

use crate::iter::iterator::SimpleIter;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    value: u32,
    len: u32,
}

#[gpu]
impl FromIterator<u32> for Results {
    fn from_iter<I: IntoIterator<Item = u32>>(iter: I) -> Self {
        let mut result = Results { value: 0, len: 0 };

        for value in iter {
            result.value = result.value * 10 + value;
            result.len += 1;
        }

        result
    }
}

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
        VALUES: [u32; 3] as Storage<[u32; 3]>,
    },
    result: Results,
    shader: {
        let iter = SimpleIter {
            values: VALUES.clone(),
            index: *START as usize,
        };

        let collected = iter.collect::<Results>();

        unsafe {
            *RESULT.as_mut_unchecked() = collected;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let values = [1, 2, 3];

    assert_eq!(runner.run(0, values).await?, Results { value: 123, len: 3 });
    assert_eq!(runner.run(1, values).await?, Results { value: 23, len: 2 });
    assert_eq!(runner.run(3, values).await?, Results { value: 0, len: 0 });

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
