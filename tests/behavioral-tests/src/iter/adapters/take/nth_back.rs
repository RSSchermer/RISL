#![cfg(feature = "test_iter_adapters_take_nth_back")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    value: u32,
    resumed_value: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        A: [u32] as Storage<[u32]>,
        TAKE: u32 as Uniform<u32>,
        N: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut iter = A.iter().copied().take(*TAKE as usize);

        let value = iter.nth_back(*N as usize).unwrap_or(NONE);
        let resumed_value = iter.next_back().unwrap_or(NONE);

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                value,
                resumed_value,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3, 4];

    // Index zero produces the last taken item.
    assert_eq!(
        runner.run(a, 2, 0).await?,
        Results {
            value: 2,
            resumed_value: 1
        }
    );
    // An index smaller than the taken number of items produces the item at the index when counting
    // from the back.
    assert_eq!(
        runner.run(a, 3, 1).await?,
        Results {
            value: 2,
            resumed_value: 1
        }
    );
    // An index equal to the taken number of items produces None, even though the source contains
    // an item at the index.
    assert_eq!(
        runner.run(a, 2, 2).await?,
        Results {
            value: NONE,
            resumed_value: NONE
        }
    );
    // An index smaller than the taken number of items, but larger than the number of items in the
    // source, produces None,
    assert_eq!(
        runner.run(a, 6, 4).await?,
        Results {
            value: NONE,
            resumed_value: NONE
        }
    );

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

    use super::{NONE, Results};

    test_runner! {
        name: Runner,
        inputs: {
            VALUE: u32 as Uniform<u32>,
            TAKE: u32 as Uniform<u32>,
            N: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let mut iter = core::iter::repeat(*VALUE).take(*TAKE as usize);

            let value = iter.nth_back(*N as usize).unwrap_or(NONE);
            let resumed_value = iter.next_back().unwrap_or(NONE);

            unsafe {
                *RESULT.as_mut_unchecked() = Results {
                    value,
                    resumed_value,
                };
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        // Repeat's reverse specialization consumes the selected item and skipped items.
        assert_eq!(
            runner.run(3, 3, 1).await?,
            Results {
                value: 3,
                resumed_value: 3
            }
        );
        // An index at the limit exhausts the finite prefix of an infinite source.
        assert_eq!(
            runner.run(3, 2, 2).await?,
            Results {
                value: NONE,
                resumed_value: NONE
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}
