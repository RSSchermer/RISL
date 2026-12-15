#![cfg(feature = "test_option_clone_from")]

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

    fn clone_from(&mut self, source: &Self) {
        self.0 = source.0 + 200;
    }
}

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    destination: u32,
    source: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        SRC_HAS_VALUE: u32 as Uniform<u32>,
        DST_HAS_VALUE: u32 as Uniform<u32>,
        SRC_VALUE: u32 as Uniform<u32>,
        DST_VALUE: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let source = if *SRC_HAS_VALUE != 0 {
            Some(Item(*SRC_VALUE))
        } else {
            None
        };

        let mut destination = if *DST_HAS_VALUE != 0 {
            Some(Item(*DST_VALUE))
        } else {
            None
        };

        destination.clone_from(&source);

        let destination = match destination {
            Some(value) => value.0,
            None => NONE,
        };

        let source = match source {
            Some(value) => value.0,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { destination, source };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 1, 42, 7).await?,
        Results {
            destination: 242,
            source: 42,
        }
    );
    assert_eq!(
        runner.run(1, 0, 42, 7).await?,
        Results {
            destination: 142,
            source: 42,
        }
    );
    assert_eq!(
        runner.run(0, 1, 42, 7).await?,
        Results {
            destination: NONE,
            source: NONE,
        }
    );
    assert_eq!(
        runner.run(0, 0, 42, 7).await?,
        Results {
            destination: NONE,
            source: NONE,
        }
    );

    Ok(())
}

#[test]
fn test_option_clone_from() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
