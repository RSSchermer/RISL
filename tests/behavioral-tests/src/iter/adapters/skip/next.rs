#![cfg(feature = "test_iter_adapters_skip_next")]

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
    result: [u32; 6],
    shader: {
        let mut iter = A.iter().copied().skip(*SKIP as usize);

        unsafe {
            let result = RESULT.as_mut_unchecked();

            let mut i = 0;

            while i < 6 {
                *result.get_unchecked_mut(i) = match iter.next() {
                    Some(value) => value,
                    None => NONE,
                };

                i += 1;
            }
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3, 4];

    // A zero skip returns every source item, followed by repeated None results.
    assert_eq!(runner.run(a, 0).await?, [1, 2, 3, 4, NONE, NONE]);
    // Skipping one starts at the second item.
    assert_eq!(runner.run(a, 1).await?, [2, 3, 4, NONE, NONE, NONE]);
    // Skipping the exact source length produces no items.
    assert_eq!(
        runner.run(a, 4).await?,
        [NONE, NONE, NONE, NONE, NONE, NONE]
    );
    // A skip beyond the source length produces no items.
    assert_eq!(
        runner.run(a, 6).await?,
        [NONE, NONE, NONE, NONE, NONE, NONE]
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
