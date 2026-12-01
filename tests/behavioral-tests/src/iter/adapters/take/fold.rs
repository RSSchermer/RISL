#![cfg(feature = "test_iter_adapters_take_fold")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

test_runner! {
    name: Runner,
    inputs: {
        A: [u32] as Storage<[u32]>,
        TAKE: u32 as Uniform<u32>,
    },
    result: u32,
    shader: {
        let iter = A.iter().copied().take(*TAKE as usize);

        let value = iter.fold(8, |acc, value| acc * 10 + value);

        unsafe {
            *RESULT.as_mut_unchecked() = value;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3, 4];

    // Taking no items preserves the initial accumulator.
    assert_eq!(runner.run(a, 0).await?, 8);
    // When taking a subset of the items, folds only the taken items.
    assert_eq!(runner.run(a, 2).await?, 812);
    // Taking exactly the source length folds every item.
    assert_eq!(runner.run(a, 4).await?, 81234);
    // Taking past the end folds every item.
    assert_eq!(runner.run(a, 6).await?, 81234);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
