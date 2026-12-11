#![cfg(feature = "test_ops_range_inclusive_into_inner")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    start: u32,
    end: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
        END: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let range = *START..=*END;
        let (start, end) = range.into_inner();

        unsafe {
            *RESULT.as_mut_unchecked() = Results { start, end };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(2, 5).await?, Results { start: 2, end: 5 });
    assert_eq!(runner.run(5, 2).await?, Results { start: 5, end: 2 });

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
