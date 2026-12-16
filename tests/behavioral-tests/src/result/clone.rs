#![cfg(feature = "test_result_clone")]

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

#[gpu]
struct ErrorItem(u32);

#[gpu]
impl Clone for ErrorItem {
    fn clone(&self) -> Self {
        ErrorItem(self.0 + 200)
    }
}

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    cloned_ok: u32,
    cloned_err: u32,
    source_ok: u32,
    source_err: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        IS_OK: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        ERROR: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let source = if *IS_OK != 0 { Ok(Item(*VALUE)) } else { Err(ErrorItem(*ERROR)) };

        let (cloned_ok, cloned_err) = match source.clone() {
            Ok(value) => (value.0, NONE),
            Err(error) => (NONE, error.0),
        };

        let (source_ok, source_err) = match source {
            Ok(value) => (value.0, NONE),
            Err(error) => (NONE, error.0),
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { cloned_ok, cloned_err, source_ok, source_err };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 42, 7).await?,
        Results {
            cloned_ok: 142,
            cloned_err: NONE,
            source_ok: 42,
            source_err: NONE,
        }
    );
    assert_eq!(
        runner.run(0, 42, 7).await?,
        Results {
            cloned_ok: NONE,
            cloned_err: 207,
            source_ok: NONE,
            source_err: 7,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
