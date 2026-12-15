#![cfg(feature = "test_option_from_residual")]

mod option {
    use std::convert::Infallible;
    use std::error::Error;
    use std::ops::FromResidual;

    use behavioral_tests_macros::test_runner;
    use futures::FutureExt;

    test_runner! {
        name: Runner,
        inputs: {},
        result: u32,
        shader: {
            let option = <Option<u32> as FromResidual<Option<Infallible>>>::from_residual(None);

            unsafe {
                *RESULT.as_mut_unchecked() = option.is_none() as u32;
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(runner.run().await?, 1);

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

mod yeet {
    use std::error::Error;
    use std::ops::{FromResidual, Yeet};

    use behavioral_tests_macros::test_runner;
    use futures::FutureExt;

    test_runner! {
        name: Runner,
        inputs: {},
        result: u32,
        shader: {
            let option = <Option<u32> as FromResidual<Yeet<()>>>::from_residual(Yeet(()));

            unsafe {
                *RESULT.as_mut_unchecked() = option.is_none() as u32;
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(runner.run().await?, 1);

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}
