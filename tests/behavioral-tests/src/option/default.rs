#![cfg(feature = "test_option_default")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[gpu]
struct Item(u32);

test_runner! {
    name: Runner,
    inputs: {},
    result: u32,
    shader: {
        let option = Option::<Item>::default();

        let value = match option {
            Some(value) => value.0,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = value;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run().await?, NONE);

    Ok(())
}

#[test]
fn test_option_default() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
