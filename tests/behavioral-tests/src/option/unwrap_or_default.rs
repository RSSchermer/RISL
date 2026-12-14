#![cfg(feature = "test_option_unwrap_or_default")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;
use risl::gpu;

const DEFAULT: u32 = 17;

#[gpu]
struct Value(u32);

#[gpu]
impl Default for Value {
    fn default() -> Self {
        Value(DEFAULT)
    }
}

test_runner! {
    name: Runner,
    inputs: {
        HAS_VALUE: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
    },
    result: u32,
    shader: {
        let option = if *HAS_VALUE != 0 {
            Some(Value(*VALUE))
        } else {
            None
        };

        unsafe {
            *RESULT.as_mut_unchecked() = option.unwrap_or_default().0;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(1, 42).await?, 42);
    assert_eq!(runner.run(0, 42).await?, DEFAULT);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
