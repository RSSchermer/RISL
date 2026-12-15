#![cfg(feature = "test_option_branch")]

use std::error::Error;
use std::ops::{ControlFlow, Try};

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[gpu]
fn add_one(option: Option<u32>) -> Option<u32> {
    let value = option?;

    Some(value + 1)
}

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    is_continue: u32,
    value: u32,
    residual_is_none: u32,
    via_question_mark: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        HAS_VALUE: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let option = if *HAS_VALUE != 0 { Some(*VALUE) } else { None };

        let (is_continue, value, residual_is_none) = match option.branch() {
            ControlFlow::Continue(value) => (1, value, 0),
            ControlFlow::Break(residual) => (0, NONE, residual.is_none() as u32),
        };

        let via_question_mark = add_one(option).unwrap_or(NONE);

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                is_continue,
                value,
                residual_is_none,
                via_question_mark,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 42).await?,
        Results {
            is_continue: 1,
            value: 42,
            residual_is_none: 0,
            via_question_mark: 43
        }
    );
    assert_eq!(
        runner.run(0, 42).await?,
        Results {
            is_continue: 0,
            value: NONE,
            residual_is_none: 1,
            via_question_mark: NONE
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
