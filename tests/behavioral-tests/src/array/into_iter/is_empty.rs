#![cfg(feature = "test_array_into_iter_is_empty")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

test_runner! {
    name: Runner,
    inputs: {
        VALUES: [u32; 4] as Storage<[u32; 4]>,
        FRONT: u32 as Uniform<u32>,
        BACK: u32 as Uniform<u32>,
    },
    result: u32,
    shader: {
        let mut iter = IntoIterator::into_iter(*VALUES.as_ref());

        for _ in 0..*FRONT {
            iter.next();
        }

        for _ in 0..*BACK {
            iter.next_back();
        }

        unsafe {
            *RESULT.as_mut_unchecked() = if iter.is_empty() { 1 } else { 0 };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let values = [10, 20, 30, 40];

    assert_eq!(runner.run(values, 0, 0).await?, 0);
    assert_eq!(runner.run(values, 1, 1).await?, 0);
    assert_eq!(runner.run(values, 2, 2).await?, 1);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
