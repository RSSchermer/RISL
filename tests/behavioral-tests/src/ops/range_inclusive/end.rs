#![cfg(feature = "test_ops_range_inclusive_end")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    before: u32,
    after: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
        END: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut range = *START..=*END;

        let before = *range.end();

        range.next_back();

        let after = *range.end();

        unsafe {
            *RESULT.as_mut_unchecked() = Results { before, after };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(2, 5).await?,
        Results {
            before: 5,
            after: 4
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
