#![cfg(feature = "test_iter_iterator_sum")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;

test_runner! {
    name: Runner,
    inputs: {
        PRECONSUME: u32 as Uniform<u32>,
        VALUES: [u32; 4] as Storage<[u32; 4]>,
    },
    result: u32,
    shader: {
        let mut iter = VALUES.iter().copied();
        let mut i = 0;

        while i < *PRECONSUME {
            iter.next();
            i += 1;
        }

        let sum = iter.sum::<u32>();

        unsafe {
            *RESULT.as_mut_unchecked() = sum;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Adds all items in the iterator.
    assert_eq!(runner.run(0, [10, 20, 30, 40]).await?, 100);

    // Only the remaining suffix contributes to the sum.
    assert_eq!(runner.run(2, [10, 20, 30, 40]).await?, 70);

    // An exhausted iterator returns the additive identity.
    assert_eq!(runner.run(4, [10, 20, 30, 40]).await?, 0);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
