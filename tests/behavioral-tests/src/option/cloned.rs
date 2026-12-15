#![cfg(feature = "test_option_cloned")]

use empa::abi;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[gpu]
struct Item(u32);

#[gpu]
impl Clone for Item {
    fn clone(&self) -> Self {
        Item(self.0 + 100)
    }
}

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    cloned: u32,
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
            let source = Item(*VALUE);
            let option = if *HAS_VALUE != 0 { Some(&source) } else { None };

            let cloned = match option.cloned() {
                Some(value) => value.0,
                None => NONE,
            };

            unsafe {
                *RESULT.as_mut_unchecked() = Results { cloned, source: source.0 };
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(
            runner.run(1, 42).await?,
            Results {
                cloned: 142,
                source: 42,
            }
        );
        assert_eq!(
            runner.run(0, 42).await?,
            Results {
                cloned: NONE,
                source: 42,
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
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
        },
        result: Results,
        shader: {
            let mut source = Item(*VALUE);
            let option = if *HAS_VALUE != 0 { Some(&mut source) } else { None };
            let cloned = match option.cloned() {
                Some(value) => value.0,
                None => NONE,
            };

            unsafe {
                *RESULT.as_mut_unchecked() = Results { cloned, source: source.0 };
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(
            runner.run(1, 42).await?,
            Results {
                cloned: 142,
                source: 42,
            }
        );
        assert_eq!(
            runner.run(0, 42).await?,
            Results {
                cloned: NONE,
                source: 42,
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}
