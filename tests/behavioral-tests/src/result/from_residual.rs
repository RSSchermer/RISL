#![cfg(feature = "test_result_from_residual")]

use risl::gpu;

const NONE: u32 = u32::MAX;

#[gpu]
struct ConvertedError(u32);

#[gpu]
impl From<u32> for ConvertedError {
    fn from(value: u32) -> Self {
        ConvertedError(value + 100)
    }
}

mod result {
    use std::convert::Infallible;
    use std::error::Error;
    use std::ops::FromResidual;

    use behavioral_tests_macros::test_runner;
    use futures::FutureExt;

    use super::{ConvertedError, NONE};

    test_runner! {
        name: Runner,
        inputs: {
            ERROR: u32 as Uniform<u32>,
        },
        result: u32,
        shader: {
            let residual: Result<Infallible, u32> = Err(*ERROR);
            let result = <Result<u32, ConvertedError> as FromResidual<_>>::from_residual(residual);

            let error = match result {
                Ok(_) => NONE,
                Err(error) => error.0,
            };

            unsafe {
                *RESULT.as_mut_unchecked() = error;
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(runner.run(7).await?, 107);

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

    use super::{ConvertedError, NONE};

    test_runner! {
        name: Runner,
        inputs: {
            ERROR: u32 as Uniform<u32>,
        },
        result: u32,
        shader: {
            let result = <Result<u32, ConvertedError> as FromResidual<Yeet<u32>>>::from_residual(Yeet(*ERROR));

            let error = match result {
                Ok(_) => NONE,
                Err(error) => error.0,
            };

            unsafe {
                *RESULT.as_mut_unchecked() = error;
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(runner.run(7).await?, 107);

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}
