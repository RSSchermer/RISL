#![cfg(feature = "test_iter_adapters_scan_size_hint")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    lower_bound: u32,
    upper_bound: u32,
    next_value: u32,
    visited: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        A: [u32] as Storage<[u32]>,
        PRECONSUME: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut visited = 0;
        let mut iter = A.iter().copied().scan(0u32, |state, value| {
            visited = visited * 10 + value;
            *state += value;

            Some(*state)
        });

        let mut i = 0;

        while i < *PRECONSUME {
            iter.next();
            i += 1;
        }

        let (lower_bound, upper_bound) = iter.size_hint();

        let upper_bound = match upper_bound {
            Some(value) => value as u32,
            None => NONE,
        };

        let next_value = match iter.next() {
            Some(value) => value,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                lower_bound: lower_bound as u32,
                upper_bound,
                next_value,
                visited,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3];

    // Scan reports a zero lower bound and forwards the source's upper bound without scanning.
    assert_eq!(
        runner.run(a, 0).await?,
        Results {
            lower_bound: 0,
            upper_bound: 3,
            next_value: 1,
            visited: 1,
        }
    );
    // Partial consumption reduces the upper bound.
    assert_eq!(
        runner.run(a, 1).await?,
        Results {
            lower_bound: 0,
            upper_bound: 2,
            next_value: 3,
            visited: 12,
        }
    );
    // An exhausted source has exact zero bounds.
    assert_eq!(
        runner.run(a, 3).await?,
        Results {
            lower_bound: 0,
            upper_bound: 0,
            next_value: NONE,
            visited: 123,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}

mod unknown_upper {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use futures::FutureExt;

    use super::{NONE, Results};

    test_runner! {
        name: Runner,
        inputs: {
            A: [u32] as Storage<[u32]>,
        },
        result: Results,
        shader: {
            let mut source = A.iter().copied();
            let mut visited = 0;
            let mut iter = core::iter::from_fn(|| source.next()).scan(0u32, |state, value| {
                visited = visited * 10 + value;
                *state += value;

                Some(*state)
            });

            let (lower_bound, upper_bound) = iter.size_hint();

            let upper_bound = match upper_bound {
                Some(value) => value as u32,
                None => NONE,
            };

            let next_value = match iter.next() {
                Some(value) => value,
                None => NONE,
            };

            unsafe {
                *RESULT.as_mut_unchecked() = Results {
                    lower_bound: lower_bound as u32,
                    upper_bound,
                    next_value,
                    visited,
                };
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;
        let a: &[u32] = &[1, 2, 3];

        // An unknown source upper bound remains unknown, without consuming an item.
        assert_eq!(
            runner.run(a).await?,
            Results {
                lower_bound: 0,
                upper_bound: NONE,
                next_value: 1,
                visited: 1,
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}
