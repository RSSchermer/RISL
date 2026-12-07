#![cfg(feature = "test_num_u32_partial_cmp")]

use std::cmp::Ordering;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

const NONE: i32 = i32::MAX;

test_runner! {
    name: Runner,
    inputs: {
        A: u32 as Uniform<u32>,
        B: u32 as Uniform<u32>,
    },
    result: i32,
    shader: {
        let ordering = match (*A).partial_cmp(&*B) {
            Some(ordering) => ordering as i32,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = ordering;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(0, u32::MAX).await?, Ordering::Less as i32);
    assert_eq!(runner.run(u32::MAX, 0).await?, Ordering::Greater as i32);
    assert_eq!(
        runner.run(u32::MAX, u32::MAX).await?,
        Ordering::Equal as i32
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
