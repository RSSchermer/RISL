#![cfg(feature = "test_array_into_iter_empty")]

use std::array::IntoIter;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    len: u32,
    slice_len: u32,
    next: u32,
    next_back: u32,
}

test_runner! {
    name: Runner,
    inputs: {},
    result: Results,
    shader: {
        let mut iter = IntoIter::<u32, 4>::empty();
        let len = iter.len() as u32;
        let slice_len = iter.as_slice().len() as u32;

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                len,
                slice_len,
                next: iter.next().unwrap_or(NONE),
                next_back: iter.next_back().unwrap_or(NONE),
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run().await?,
        Results {
            len: 0,
            slice_len: 0,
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
