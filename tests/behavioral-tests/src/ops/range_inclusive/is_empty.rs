#![cfg(feature = "test_ops_range_inclusive_is_empty")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
        END: u32 as Uniform<u32>,
        PRECONSUME: u32 as Uniform<u32>,
    },
    result: u32,
    shader: {
        let mut range = *START..=*END;
        let mut i = 0;

        while i < *PRECONSUME {
            range.next();
            i += 1;
        }

        unsafe {
            *RESULT.as_mut_unchecked() = range.is_empty() as u32;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(2, 4, 0).await?, 0);
    assert_eq!(runner.run(3, 3, 0).await?, 0);
    assert_eq!(runner.run(5, 2, 0).await?, 1);
    assert_eq!(runner.run(2, 4, 1).await?, 0);
    assert_eq!(runner.run(3, 3, 1).await?, 1);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
