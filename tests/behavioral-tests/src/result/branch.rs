#![cfg(feature = "test_result_branch")]

use std::error::Error;
use std::ops::{ControlFlow, Try};

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[gpu]
fn add_one(result: Result<u32, u32>) -> Result<u32, u32> {
    let value = result?;

    Ok(value + 1)
}

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    continued: u32,
    residual_error: u32,
    via_question_mark_ok: u32,
    via_question_mark_err: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        IS_OK: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        ERROR: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let result = if *IS_OK != 0 { Ok(*VALUE) } else { Err(*ERROR) };

        let (continued, residual_error) = match result.branch() {
            ControlFlow::Continue(value) => (value, NONE),
            ControlFlow::Break(Err(error)) => (NONE, error),
            ControlFlow::Break(Ok(never)) => match never {},
        };

        let (via_question_mark_ok, via_question_mark_err) = match add_one(result) {
            Ok(value) => (value, NONE),
            Err(error) => (NONE, error),
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                continued,
                residual_error,
                via_question_mark_ok,
                via_question_mark_err,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 42, 7).await?,
        Results {
            continued: 42,
            residual_error: NONE,
            via_question_mark_ok: 43,
            via_question_mark_err: NONE,
        }
    );
    assert_eq!(
        runner.run(0, 42, 7).await?,
        Results {
            continued: NONE,
            residual_error: 7,
            via_question_mark_ok: NONE,
            via_question_mark_err: 7,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
