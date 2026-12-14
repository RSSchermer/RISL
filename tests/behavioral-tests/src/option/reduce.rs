#![cfg(feature = "test_option_reduce")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[gpu]
struct Left(u32);

#[gpu]
struct Right(u32);

#[gpu]
struct Combined(u32);

#[gpu]
impl From<Left> for Combined {
    fn from(value: Left) -> Self {
        Combined(value.0 + 100)
    }
}

#[gpu]
impl From<Right> for Combined {
    fn from(value: Right) -> Self {
        Combined(value.0 + 200)
    }
}

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    value: u32,
    calls: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        HAS_LEFT: u32 as Uniform<u32>,
        LEFT: u32 as Uniform<u32>,
        HAS_RIGHT: u32 as Uniform<u32>,
        RIGHT: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let left = if *HAS_LEFT != 0 { Some(Left(*LEFT)) } else { None };
        let right = if *HAS_RIGHT != 0 { Some(Right(*RIGHT)) } else { None };

        let mut calls = 0;

        let reduced = left.reduce(right, |left, right| {
            calls += 1;

            Combined(left.0 * 10 + right.0)
        });

        let value = match reduced {
            Some(Combined(value)) => value,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { value, calls };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 2, 1, 7).await?,
        Results {
            value: 27,
            calls: 1
        }
    );
    assert_eq!(
        runner.run(1, 2, 0, 7).await?,
        Results {
            value: 102,
            calls: 0
        }
    );
    assert_eq!(
        runner.run(0, 2, 1, 7).await?,
        Results {
            value: 207,
            calls: 0
        }
    );
    assert_eq!(
        runner.run(0, 2, 0, 7).await?,
        Results {
            value: NONE,
            calls: 0
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
