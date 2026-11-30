#![cfg(feature = "test_iter_adapters_skip_fold")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

test_runner! {
    name: Runner,
    inputs: {
        A: [u32] as Storage<[u32]>,
        SKIP: u32 as Uniform<u32>,
    },
    result: u32,
    shader: {
        let iter = A.iter().copied().skip(*SKIP as usize);

        let value = iter.fold(8, |acc, value| acc * 10 + value);

        unsafe {
            *RESULT.as_mut_unchecked() = value;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3, 4];

    // Skipping nothing folds all items in forward order.
    assert_eq!(runner.run(a, 0).await?, 81234);
    // Skipping the first item starts the fold at the second item.
    assert_eq!(runner.run(a, 1).await?, 8234);
    // Skipping exactly the source length preserves the initial accumulator.
    assert_eq!(runner.run(a, 4).await?, 8);
    // Skipping past the end preserves the initial accumulator.
    assert_eq!(runner.run(a, 6).await?, 8);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
