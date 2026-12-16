#![cfg(feature = "test_result_as_deref_mut")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[gpu]
struct Wrapper(u32);

#[gpu]
impl core::ops::Deref for Wrapper {
    type Target = u32;

    fn deref(&self) -> &u32 {
        &self.0
    }
}

#[gpu]
impl core::ops::DerefMut for Wrapper {
    fn deref_mut(&mut self) -> &mut u32 {
        &mut self.0
    }
}

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    borrowed_ok: u32,
    borrowed_err: u32,
    stored_ok: u32,
    stored_err: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        IS_OK: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        ERROR: u32 as Uniform<u32>,
        DELTA: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut result = if *IS_OK != 0 {
            Ok(Wrapper(*VALUE))
        } else {
            Err(*ERROR)
        };

        let (borrowed_ok, borrowed_err) = match result.as_deref_mut() {
            Ok(value) => {
                let before = *value;

                *value += *DELTA;

                (before, NONE)
            }
            Err(error) => {
                let before = *error;

                *error += *DELTA;

                (NONE, before)
            }
        };

        let (stored_ok, stored_err) = match result {
            Ok(wrapper) => (wrapper.0, NONE),
            Err(error) => (NONE, error),
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                borrowed_ok,
                borrowed_err,
                stored_ok,
                stored_err,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 42, 7, 5).await?,
        Results {
            borrowed_ok: 42,
            borrowed_err: NONE,
            stored_ok: 47,
            stored_err: NONE,
        }
    );
    assert_eq!(
        runner.run(0, 42, 7, 5).await?,
        Results {
            borrowed_ok: NONE,
            borrowed_err: 7,
            stored_ok: NONE,
            stored_err: 12,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
