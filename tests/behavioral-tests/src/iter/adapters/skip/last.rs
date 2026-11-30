#![cfg(feature = "test_iter_adapters_skip_last")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

const NONE: u32 = u32::MAX;

test_runner! {
    name: Runner,
    inputs: {
        A: [u32] as Storage<[u32]>,
        SKIP: u32 as Uniform<u32>,
    },
    result: u32,
    shader: {
        let iter = A.iter().copied().skip(*SKIP as usize);

        let value = match iter.last() {
            Some(value) => value,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = value;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3, 4];

    // After skipping zero items, last returns the source's final item.
    assert_eq!(runner.run(a, 0).await?, 4);
    // After skipping one item (from the front), last returns the source's final item.
    assert_eq!(runner.run(a, 1).await?, 4);
    // Skipping the exact length leaves no last item.
    assert_eq!(runner.run(a, 4).await?, NONE);
    // A skip beyond the source length leaves no last item.
    assert_eq!(runner.run(a, 6).await?, NONE);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
