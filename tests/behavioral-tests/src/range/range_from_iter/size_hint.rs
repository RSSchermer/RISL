#![cfg(feature = "test_range_range_from_iter_size_hint")]

use core::range::RangeFrom;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    lower_bound_is_max: u32,
    upper_bound_is_none: u32,
}

test_runner! {
    name: Runner,
    inputs: {},
    result: Results,
    shader: {
        let iter = RangeFrom { start: 2u32 }.into_iter();
        let (lower_bound, upper_bound) = iter.size_hint();

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                lower_bound_is_max: (lower_bound == usize::MAX) as u32,
                upper_bound_is_none: upper_bound.is_none() as u32,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run().await?,
        Results {
            lower_bound_is_max: 1,
            upper_bound_is_none: 1,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
