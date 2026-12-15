#![cfg(feature = "test_option_from")]

use empa::abi;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[gpu]
struct Item(u32);

mod owned {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use empa::abi;
    use futures::FutureExt;
    use risl::gpu;

    use super::{Item, NONE};

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        value: u32,
    }

    test_runner! {
        name: Runner,
        inputs: {
            VALUE: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let option = Option::<Item>::from(Item(*VALUE));

            let value = match option {
                Some(value) => value.0,
                None => NONE,
            };

            unsafe {
                *RESULT.as_mut_unchecked() = Results { value };
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(runner.run(42).await?, Results { value: 42 });

        Ok(())
    }

    #[test]
    fn test_option_from() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    borrowed: u32,
    source: u32,
}

mod shared {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use futures::FutureExt;

    use super::{Item, NONE, Results};

    test_runner! {
        name: Runner,
        inputs: {
            HAS_VALUE: u32 as Uniform<u32>,
            VALUE: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let source = if *HAS_VALUE != 0 {
                Some(Item(*VALUE))
            } else {
                None
            };

            let borrowed = match Option::<&Item>::from(&source) {
                Some(value) => value.0,
                None => NONE,
            };

            let source = match source {
                Some(value) => value.0,
                None => NONE,
            };

            unsafe {
                *RESULT.as_mut_unchecked() = Results { borrowed, source };
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(
            runner.run(1, 42).await?,
            Results {
                borrowed: 42,
                source: 42,
            }
        );
        assert_eq!(
            runner.run(0, 42).await?,
            Results {
                borrowed: NONE,
                source: NONE,
            }
        );

        Ok(())
    }

    #[test]
    fn test_option_from() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

mod mutable {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use futures::FutureExt;

    use super::{Item, NONE, Results};

    test_runner! {
        name: Runner,
        inputs: {
            HAS_VALUE: u32 as Uniform<u32>,
            VALUE: u32 as Uniform<u32>,
            DELTA: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let mut source = if *HAS_VALUE != 0 {
                Some(Item(*VALUE))
            } else {
                None
            };

            let borrowed = match Option::<&mut Item>::from(&mut source) {
                Some(value) => {
                    value.0 += *DELTA;

                    value.0
                }
                None => NONE,
            };

            let source = match source {
                Some(value) => value.0,
                None => NONE,
            };

            unsafe {
                *RESULT.as_mut_unchecked() = Results { borrowed, source };
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(
            runner.run(1, 42, 7).await?,
            Results {
                borrowed: 49,
                source: 49,
            }
        );
        assert_eq!(
            runner.run(0, 42, 7).await?,
            Results {
                borrowed: NONE,
                source: NONE,
            }
        );

        Ok(())
    }

    #[test]
    fn test_option_from() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}
