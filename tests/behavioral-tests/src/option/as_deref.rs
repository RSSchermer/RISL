#![cfg(feature = "test_option_as_deref")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    accessed: u32,
    source: u32,
}

#[gpu]
struct Wrapper(u32);

#[gpu]
impl core::ops::Deref for Wrapper {
    type Target = u32;

    fn deref(&self) -> &u32 {
        &self.0
    }
}

test_runner! {
    name: Runner,
    inputs: {
        HAS_VALUE: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let option = if *HAS_VALUE != 0 {
            Some(Wrapper(*VALUE))
        } else {
            None
        };

        let accessed = match option.as_deref() {
            Some(value) => *value,
            None => NONE,
        };

        let source = match &option {
            Some(wrapper) => wrapper.0,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { accessed, source };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // None stays None.
    assert_eq!(
        runner.run(0, 7).await?,
        Results {
            accessed: NONE,
            source: NONE,
        }
    );
    // Some yields a reference to the deref target; the source is unchanged.
    assert_eq!(
        runner.run(1, 42).await?,
        Results {
            accessed: 42,
            source: 42,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
