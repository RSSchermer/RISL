#![cfg(feature = "test_iter_step_isize_backward_checked")]

use std::error::Error;
use std::iter::Step;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    is_some: u32,
    value: i32,
}

test_runner! {
    name: Runner,
    inputs: {
        START: i32 as Uniform<i32>,
        COUNT: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let (is_some, value) = match isize::backward_checked(*START as isize, *COUNT as usize) {
            Some(value) => (1, value),
            None => (0, 0),
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { is_some, value: value as i32 };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Stepping backward within the range returns the resulting value.
    assert_eq!(
        runner.run(7, 3).await?,
        Results {
            is_some: 1,
            value: 4
        }
    );
    // Zero steps preserve the starting value.
    assert_eq!(
        runner.run(-7, 0).await?,
        Results {
            is_some: 1,
            value: -7
        }
    );
    // Stepping exactly to the lower boundary returns Some(isize::MIN) (GPU32).
    assert_eq!(
        runner.run(i32::MIN + 3, 3).await?,
        Results {
            is_some: 1,
            value: i32::MIN
        }
    );
    // Stepping below the lower boundary returns None.
    assert_eq!(
        runner.run(i32::MIN + 3, 4).await?,
        Results {
            is_some: 0,
            value: 0
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
