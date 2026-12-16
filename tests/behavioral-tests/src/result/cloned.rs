#![cfg(feature = "test_result_cloned")]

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
    cloned_ok: u32,
    cloned_err: u32,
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
            IS_OK: u32 as Uniform<u32>,
            VALUE: u32 as Uniform<u32>,
            ERROR: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let source = Item(*VALUE);
            let result = if *IS_OK != 0 { Ok(&source) } else { Err(*ERROR) };

            let (cloned_ok, cloned_err) = match result.cloned() {
                Ok(value) => (value.0, NONE),
                Err(error) => (NONE, error),
            };

            unsafe {
                *RESULT.as_mut_unchecked() = Results { cloned_ok, cloned_err, source: source.0 };
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(
            runner.run(1, 42, 7).await?,
            Results {
                cloned_ok: 142,
                cloned_err: NONE,
                source: 42,
            }
        );
        assert_eq!(
            runner.run(0, 42, 7).await?,
            Results {
                cloned_ok: NONE,
                cloned_err: 7,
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
            IS_OK: u32 as Uniform<u32>,
            VALUE: u32 as Uniform<u32>,
            ERROR: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let mut source = Item(*VALUE);
            let result = if *IS_OK != 0 { Ok(&mut source) } else { Err(*ERROR) };

            let (cloned_ok, cloned_err) = match result.cloned() {
                Ok(value) => (value.0, NONE),
                Err(error) => (NONE, error),
            };

            unsafe {
                *RESULT.as_mut_unchecked() = Results { cloned_ok, cloned_err, source: source.0 };
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(
            runner.run(1, 42, 7).await?,
            Results {
                cloned_ok: 142,
                cloned_err: NONE,
                source: 42,
            }
        );
        assert_eq!(
            runner.run(0, 42, 7).await?,
            Results {
                cloned_ok: NONE,
                cloned_err: 7,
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
