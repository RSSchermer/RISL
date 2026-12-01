#![cfg(feature = "test_iter_adapters_take_rfold")]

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

        let value = iter.rfold(8, |acc, value| acc * 10 + value);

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
    // A reverse fold visits only the taken items, starting at the last taken item.
    assert_eq!(runner.run(a, 2).await?, 821);
    // Taking exactly the source length folds every item in reverse order.
    assert_eq!(runner.run(a, 4).await?, 84321);
    // Taking past the end folds every item in reverse order.
    assert_eq!(runner.run(a, 6).await?, 84321);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}

mod repeat {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use futures::FutureExt;

    test_runner! {
        name: Runner,
        inputs: {
            VALUE: u32 as Uniform<u32>,
            TAKE: u32 as Uniform<u32>,
        },
        result: u32,
        shader: {
            let iter = core::iter::repeat(*VALUE).take(*TAKE as usize);

            let value = iter.rfold(8, |acc, value| acc * 10 + value);

            unsafe {
                *RESULT.as_mut_unchecked() = value;
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        // A zero limit preserves the initial accumulator for the repeat specialization.
        assert_eq!(runner.run(3, 0).await?, 8);
        // The repeat specialization reverse-folds exactly the taken number of items.
        assert_eq!(runner.run(3, 2).await?, 833);

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}
