#![cfg(feature = "test_option_clone")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[gpu]
struct Item(u32);

#[gpu]
impl Clone for Item {
    fn clone(&self) -> Self {
        Item(self.0 + 100)
    }
}

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    cloned: u32,
    source: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        HAS_VALUE: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let source = if *HAS_VALUE != 0 {
            Some(Item(*VALUE))
        } else {
            None
        };

        let cloned = match source.clone() {
            Some(value) => value.0,
            None => NONE,
        };

        let source = match source {
            Some(value) => value.0,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { cloned, source };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 42).await?,
        Results {
            cloned: 142,
            source: 42,
        }
    );
    assert_eq!(
        runner.run(0, 42).await?,
        Results {
            cloned: NONE,
            source: NONE,
        }
    );

    Ok(())
}

#[test]
fn test_option_clone() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
