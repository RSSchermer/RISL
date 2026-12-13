#![cfg(feature = "test_array_into_iter_new")]
#![allow(deprecated)]

use std::array::IntoIter;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

const NONE: u32 = u32::MAX;

test_runner! {
    name: Runner,
    inputs: {
        VALUES: [u32; 3] as Storage<[u32; 3]>,
    },
    result: [u32; 4],
    shader: {
        let mut iter = IntoIter::new(*VALUES.as_ref());

        unsafe {
            *RESULT.as_mut_unchecked() = [
                iter.next().unwrap_or(NONE),
                iter.next().unwrap_or(NONE),
                iter.next().unwrap_or(NONE),
                iter.next().unwrap_or(NONE),
            ];
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run([10, 20, 30]).await?, [10, 20, 30, NONE]);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
