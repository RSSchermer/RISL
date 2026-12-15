#![cfg(feature = "test_option_eq")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

test_runner! {
    name: Runner,
    inputs: {
        HAS_LEFT: u32 as Uniform<u32>,
        LEFT: u32 as Uniform<u32>,
        HAS_RIGHT: u32 as Uniform<u32>,
        RIGHT: u32 as Uniform<u32>,
    },
    result: u32,
    shader: {
        let left = if *HAS_LEFT != 0 { Some(*LEFT) } else { None };
        let right = if *HAS_RIGHT != 0 { Some(*RIGHT) } else { None };

        unsafe {
            *RESULT.as_mut_unchecked() = left.eq(&right) as u32;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(1, 7, 1, 7).await?, 1);
    assert_eq!(runner.run(1, 2, 1, 7).await?, 0);
    assert_eq!(runner.run(1, 7, 1, 2).await?, 0);
    assert_eq!(runner.run(1, 7, 0, 7).await?, 0);
    assert_eq!(runner.run(0, 7, 1, 7).await?, 0);
    assert_eq!(runner.run(0, 2, 0, 7).await?, 1);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
