#![cfg(feature = "test_result_copied")]

use empa::abi;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    copied_ok: u32,
    copied_err: u32,
    source: u32,
}

mod shared {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use futures::FutureExt;

    use super::{NONE, Results};

    test_runner! {
        name: Runner,
        inputs: {
            IS_OK: u32 as Uniform<u32>,
            VALUE: u32 as Uniform<u32>,
            ERROR: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let source = *VALUE;
            let result = if *IS_OK != 0 { Ok(&source) } else { Err(*ERROR) };

            let (copied_ok, copied_err) = match result.copied() {
                Ok(value) => (value, NONE),
                Err(error) => (NONE, error),
            };

            unsafe {
                *RESULT.as_mut_unchecked() = Results { copied_ok, copied_err, source };
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(
            runner.run(1, 42, 7).await?,
            Results {
                copied_ok: 42,
                copied_err: NONE,
                source: 42,
            }
        );
        assert_eq!(
            runner.run(0, 42, 7).await?,
            Results {
                copied_ok: NONE,
                copied_err: 7,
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

    use super::{NONE, Results};

    test_runner! {
        name: Runner,
        inputs: {
            IS_OK: u32 as Uniform<u32>,
            VALUE: u32 as Uniform<u32>,
            ERROR: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let mut source = *VALUE;
            let result = if *IS_OK != 0 { Ok(&mut source) } else { Err(*ERROR) };

            let (copied_ok, copied_err) = match result.copied() {
                Ok(value) => (value, NONE),
                Err(error) => (NONE, error),
            };

            unsafe {
                *RESULT.as_mut_unchecked() = Results { copied_ok, copied_err, source };
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(
            runner.run(1, 42, 7).await?,
            Results {
                copied_ok: 42,
                copied_err: NONE,
                source: 42,
            }
        );
        assert_eq!(
            runner.run(0, 42, 7).await?,
            Results {
                copied_ok: NONE,
                copied_err: 7,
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
