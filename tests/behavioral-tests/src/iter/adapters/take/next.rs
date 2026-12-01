#![cfg(feature = "test_iter_adapters_take_next")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

const NONE: u32 = u32::MAX;

test_runner! {
    name: Runner,
    inputs: {
        A: [u32] as Storage<[u32]>,
        TAKE: u32 as Uniform<u32>,
    },
    result: [u32; 6],
    shader: {
        let mut iter = A.iter().copied().take(*TAKE as usize);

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

    // Taking zero items is immediately exhausted.
    assert_eq!(
        runner.run(a, 0).await?,
        [NONE, NONE, NONE, NONE, NONE, NONE]
    );
    // Taking 2 items exhausts the iterator after 2 items.
    assert_eq!(runner.run(a, 2).await?, [1, 2, NONE, NONE, NONE, NONE]);
    // Taking the exact source length returns every item.
    assert_eq!(runner.run(a, 4).await?, [1, 2, 3, 4, NONE, NONE]);
    // Taking more than the source length returns every item.
    assert_eq!(runner.run(a, 6).await?, [1, 2, 3, 4, NONE, NONE]);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
