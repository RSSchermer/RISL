#![cfg(feature = "test_iter_step_usize_forward_checked")]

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
    value: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
        COUNT: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let (is_some, value) = match usize::forward_checked(*START as usize, *COUNT as usize) {
            Some(value) => (1, value as u32),
            None => (0, 0),
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { is_some, value };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Advancing within the range returns Some.
    assert_eq!(
        runner.run(7, 3).await?,
        Results {
            is_some: 1,
            value: 10
        }
    );
    // Zero steps preserve the starting value.
    assert_eq!(
        runner.run(7, 0).await?,
        Results {
            is_some: 1,
            value: 7
        }
    );
    // Stepping exactly to the upper boundary returns Some(usize::MAX).
    assert_eq!(
        runner.run(u32::MAX - 3, 3).await?,
        Results {
            is_some: 1,
            value: u32::MAX
        }
    );
    // Stepping above the upper boundary returns None.
    assert_eq!(
        runner.run(u32::MAX - 3, 4).await?,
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
