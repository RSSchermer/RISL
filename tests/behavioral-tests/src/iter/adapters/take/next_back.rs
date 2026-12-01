#![cfg(feature = "test_iter_adapters_take_next_back")]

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
                *result.get_unchecked_mut(i) = match iter.next_back() {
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

    // Taking zero items is immediately exhausted in reverse too.
    assert_eq!(
        runner.run(a, 0).await?,
        [NONE, NONE, NONE, NONE, NONE, NONE]
    );
    // Taking 2 items produces the first 2 items in reverse order.
    assert_eq!(runner.run(a, 2).await?, [2, 1, NONE, NONE, NONE, NONE]);
    // Taking the exact source length returns every item in reverse.
    assert_eq!(runner.run(a, 4).await?, [4, 3, 2, 1, NONE, NONE]);
    // Taking more than the source length returns every item in reverse.
    assert_eq!(runner.run(a, 6).await?, [4, 3, 2, 1, NONE, NONE]);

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

    use super::NONE;

    test_runner! {
        name: Runner,
        inputs: {
            VALUE: u32 as Uniform<u32>,
            TAKE: u32 as Uniform<u32>,
        },
        result: [u32; 4],
        shader: {
            let mut iter = core::iter::repeat(*VALUE).take(*TAKE as usize);

            unsafe {
                let result = RESULT.as_mut_unchecked();

                let mut i = 0;

                while i < 4 {
                    *result.get_unchecked_mut(i) = iter.next_back().unwrap_or(NONE);

                    i += 1;
                }
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        // Repeat has its own reverse implementation, bounded by the take count.
        assert_eq!(runner.run(3, 2).await?, [3, 3, NONE, NONE]);
        // A zero limit exhausts even an infinite source.
        assert_eq!(runner.run(3, 0).await?, [NONE, NONE, NONE, NONE]);

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}
