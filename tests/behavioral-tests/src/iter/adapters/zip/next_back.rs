#![cfg(feature = "test_iter_adapters_zip_next_back")]

mod array {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use empa::abi;
    use futures::FutureExt;
    use risl::gpu;

    const NONE: u32 = u32::MAX;

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        a_values: [u32; 5],
        b_values: [u32; 5],
    }

    test_runner! {
        name: Runner,
        inputs: {
            A: [u32; 4] as Storage<[u32; 4]>,
            B: [u32; 4] as Storage<[u32; 4]>,
            A_START: u32 as Uniform<u32>,
            B_START: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let mut a = IntoIterator::into_iter(*A.as_ref());
            let mut b = IntoIterator::into_iter(*B.as_ref());

            for _ in 0..*A_START {
                a.next();
            }

            for _ in 0..*B_START {
                b.next();
            }

            let mut iter = a.zip(b);

            unsafe {
                let result = RESULT.as_mut_unchecked();

                for i in 0..5 {
                    // Mix directions, then check repeated exhaustion from the back.
                    let pair = if i == 0 || i == 2 {
                        iter.next()
                    } else {
                        iter.next_back()
                    };
                    let (a, b) = pair.unwrap_or((NONE, NONE));

                    *result.a_values.get_unchecked_mut(i) = a;
                    *result.b_values.get_unchecked_mut(i) = b;
                }
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;
        let a = [1, 2, 3, 4];
        let b = [5, 6, 7, 8];

        assert_eq!(
            runner.run(a, b, 1, 1).await?,
            Results {
                a_values: [2, 4, 3, NONE, NONE],
                b_values: [6, 8, 7, NONE, NONE],
            }
        );
        assert_eq!(
            runner.run(a, b, 2, 1).await?,
            Results {
                a_values: [3, 4, NONE, NONE, NONE],
                b_values: [6, 7, NONE, NONE, NONE],
            }
        );
        assert_eq!(
            runner.run(a, b, 1, 2).await?,
            Results {
                a_values: [2, 3, NONE, NONE, NONE],
                b_values: [7, 8, NONE, NONE, NONE],
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    a_values: [u32; 5],
    b_values: [u32; 5],
}

test_runner! {
    name: Runner,
    inputs: {
        A: [u32] as Storage<[u32]>,
        B: [u32] as Storage<[u32]>,
        A_LEN: u32 as Uniform<u32>,
        B_LEN: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let a = unsafe { A.get_unchecked(..(*A_LEN as usize)) };
        let b = unsafe { B.get_unchecked(..(*B_LEN as usize)) };
        let mut iter = a.iter().zip(b.iter());

        unsafe {
            let result = RESULT.as_mut_unchecked();

            let mut i = 0;

            while i < 5 {
                let (a, b) = match iter.next_back() {
                    Some((a, b)) => (*a, *b),
                    None => (NONE, NONE),
                };

                *result.a_values.get_unchecked_mut(i) = a;
                *result.b_values.get_unchecked_mut(i) = b;

                i += 1;
            }
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3];
    let b: &[u32] = &[4, 5, 6];

    // Equal-length slices yield corresponding pairs in reverse.
    assert_eq!(
        runner.run(a, b, 3, 3).await?,
        Results {
            a_values: [3, 2, 1, NONE, NONE],
            b_values: [6, 5, 4, NONE, NONE],
        }
    );
    // The left slice limits the number of pairs when it is shorter.
    assert_eq!(
        runner.run(a, b, 2, 3).await?,
        Results {
            a_values: [2, 1, NONE, NONE, NONE],
            b_values: [5, 4, NONE, NONE, NONE],
        }
    );
    // The right slice limits the number of pairs when it is shorter.
    assert_eq!(
        runner.run(a, b, 3, 2).await?,
        Results {
            a_values: [2, 1, NONE, NONE, NONE],
            b_values: [5, 4, NONE, NONE, NONE],
        }
    );
    // An empty left slice produces no pairs.
    assert_eq!(
        runner.run(a, b, 0, 3).await?,
        Results {
            a_values: [NONE, NONE, NONE, NONE, NONE],
            b_values: [NONE, NONE, NONE, NONE, NONE],
        }
    );
    // An empty right slice produces no pairs.
    assert_eq!(
        runner.run(a, b, 3, 0).await?,
        Results {
            a_values: [NONE, NONE, NONE, NONE, NONE],
            b_values: [NONE, NONE, NONE, NONE, NONE],
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}

mod mutable {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use empa::abi;
    use futures::FutureExt;
    use risl::gpu;

    use super::NONE;

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        a_values: [u32; 3],
        b_values: [u32; 3],
        values: [u32; 3],
    }

    test_runner! {
        name: Runner,
        inputs: {
            A: [u32] as Storage<[u32]>,
            B: [u32] as Storage<[u32]>,
        },
        result: Results,
        shader: {
            let mut values = unsafe {
                [*A.get_unchecked(0), *A.get_unchecked(1), *A.get_unchecked(2)]
            };
            let mut iter = values.iter_mut().zip(B.iter());

            unsafe {
                let result = RESULT.as_mut_unchecked();

                let mut i = 0;

                while i < 3 {
                    let (a, b) = match iter.next_back() {
                        Some((a, b)) => {
                            *a += *b;

                            (*a, *b)
                        }
                        None => (NONE, NONE),
                    };

                    *result.a_values.get_unchecked_mut(i) = a;
                    *result.b_values.get_unchecked_mut(i) = b;

                    i += 1;
                }

                result.values = values;
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;
        let a: &[u32] = &[1, 2, 3];
        let b: &[u32] = &[4, 5, 6];

        // Reverse access returns distinct mutable references to each corresponding element.
        assert_eq!(
            runner.run(a, b).await?,
            Results {
                a_values: [9, 7, 5],
                b_values: [6, 5, 4],
                values: [5, 7, 9],
            }
        );
        // The unmatched left tail is not mutated.
        assert_eq!(
            runner.run(a, &b[..2]).await?,
            Results {
                a_values: [7, 5, NONE],
                b_values: [5, 4, NONE],
                values: [5, 7, 3],
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}
