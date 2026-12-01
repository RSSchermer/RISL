#![cfg(feature = "test_iter_step_isize_steps_between")]

use std::error::Error;
use std::iter::Step;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    lower_bound: u32,
    upper_bound: u32,
    has_upper_bound: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        START: i32 as Uniform<i32>,
        END: i32 as Uniform<i32>,
    },
    result: Results,
    shader: {
        let (lower_bound, upper_bound) = isize::steps_between(&(*START as isize), &(*END as isize));
        let (upper_bound, has_upper_bound) = match upper_bound {
            Some(value) => (value as u32, 1),
            None => (0, 0),
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                lower_bound: lower_bound as u32,
                upper_bound,
                has_upper_bound,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Ascending negative endpoints give the exact distance in both bounds.
    assert_eq!(
        runner.run(-7, -3).await?,
        Results {
            lower_bound: 4,
            upper_bound: 4,
            has_upper_bound: 1
        }
    );
    // Equal endpoints have an exact zero distance.
    assert_eq!(
        runner.run(-7, -7).await?,
        Results {
            lower_bound: 0,
            upper_bound: 0,
            has_upper_bound: 1
        }
    );
    // Descending endpoints return (0, None), not an exact zero.
    assert_eq!(
        runner.run(3, -3).await?,
        Results {
            lower_bound: 0,
            upper_bound: 0,
            has_upper_bound: 0
        }
    );
    // The full isize (GPU32) distance fits GPU usize, including Some(u32::MAX).
    assert_eq!(
        runner.run(i32::MIN, i32::MAX).await?,
        Results {
            lower_bound: u32::MAX,
            upper_bound: u32::MAX,
            has_upper_bound: 1
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
