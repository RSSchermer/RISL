#![cfg(feature = "test_option_as_deref_mut")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    returned: u32,
    stored: u32,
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

#[gpu]
impl core::ops::DerefMut for Wrapper {
    fn deref_mut(&mut self) -> &mut u32 {
        &mut self.0
    }
}

test_runner! {
    name: Runner,
    inputs: {
        HAS_VALUE: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        DELTA: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut option = if *HAS_VALUE != 0 {
            Some(Wrapper(*VALUE))
        } else {
            None
        };

        let returned = match option.as_deref_mut() {
            Some(value) => {
                let original = *value;

                *value += *DELTA;

                original
            }
            None => NONE,
        };

        let stored = match &option {
            Some(wrapper) => wrapper.0,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { returned, stored };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(0, 7, 5).await?,
        Results {
            returned: NONE,
            stored: NONE,
        }
    );
    assert_eq!(
        runner.run(1, 42, 5).await?,
        Results {
            returned: 42,
            stored: 47,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
