#![cfg(feature = "test_option_copied")]

use empa::abi;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    copied: u32,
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
            HAS_VALUE: u32 as Uniform<u32>,
            VALUE: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let source = *VALUE;
            let option = if *HAS_VALUE != 0 { Some(&source) } else { None };
            let copied = option.copied().unwrap_or(NONE);

            unsafe {
                *RESULT.as_mut_unchecked() = Results { copied, source };
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(
            runner.run(1, 42).await?,
            Results {
                copied: 42,
                source: 42,
            }
        );
        assert_eq!(
            runner.run(0, 42).await?,
            Results {
                copied: NONE,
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
            HAS_VALUE: u32 as Uniform<u32>,
            VALUE: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let mut source = *VALUE;
            let option = if *HAS_VALUE != 0 { Some(&mut source) } else { None };
            let copied = option.copied().unwrap_or(NONE);

            unsafe {
                *RESULT.as_mut_unchecked() = Results { copied, source };
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(
            runner.run(1, 42).await?,
            Results {
                copied: 42,
                source: 42,
            }
        );
        assert_eq!(
            runner.run(0, 42).await?,
            Results {
                copied: NONE,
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
