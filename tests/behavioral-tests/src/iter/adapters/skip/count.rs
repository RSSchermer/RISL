#![cfg(feature = "test_iter_adapters_skip_count")]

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

        unsafe {
            *RESULT.as_mut_unchecked() = iter.count() as u32;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3, 4];

    // When zero items are skipped, count reproduces the inner iterator's count.
    assert_eq!(runner.run(a, 0).await?, 4);
    // Skipped items are excluded from the count.
    assert_eq!(runner.run(a, 1).await?, 3);
    // Skipping the exact length leaves reports a count of zero.
    assert_eq!(runner.run(a, 4).await?, 0);
    // Skipping beyond the source length reports a count of zero.
    assert_eq!(runner.run(a, 6).await?, 0);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
