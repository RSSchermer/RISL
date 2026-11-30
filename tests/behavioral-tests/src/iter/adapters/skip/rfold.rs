#![cfg(feature = "test_iter_adapters_skip_rfold")]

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

        let value = iter.rfold(8, |acc, value| acc * 10 + value);

        unsafe {
            *RESULT.as_mut_unchecked() = value;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3, 4];

    // Skipping zero items folds all items in reverse order.
    assert_eq!(runner.run(a, 0).await?, 84321);
    // Skipping one item from the front causes the reverse-fold to stop one item early.
    assert_eq!(runner.run(a, 1).await?, 8432);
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
