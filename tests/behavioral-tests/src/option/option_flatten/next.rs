#![cfg(feature = "test_option_option_flatten_next")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

const NONE: u32 = u32::MAX;

test_runner! {
    name: Runner,
    inputs: {
        HAS_VALUE: u32 as Uniform<u32>,
        START: u32 as Uniform<u32>,
        END: u32 as Uniform<u32>,
    },
    result: [u32; 5],
    shader: {
        let option = if *HAS_VALUE != 0 {
            Some(*START..*END)
        } else {
            None
        };

        let mut iter = option.into_flat_iter();

        unsafe {
            let result = RESULT.as_mut_unchecked();

            let mut i = 0;

            while i < 5 {
                *result.get_unchecked_mut(i) = iter.next().unwrap_or(NONE);
                i += 1;
            }
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(1, 2, 5).await?, [2, 3, 4, NONE, NONE]);
    assert_eq!(runner.run(1, 3, 3).await?, [NONE; 5]);
    assert_eq!(runner.run(0, 2, 5).await?, [NONE; 5]);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
