#![cfg(feature = "test_num_i32_cmp")]

use std::cmp::Ordering;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

test_runner! {
    name: Runner,
    inputs: {
        A: i32 as Uniform<i32>,
        B: i32 as Uniform<i32>,
    },
    result: i32,
    shader: {
        let ordering = (*A).cmp(&*B);

        unsafe {
            *RESULT.as_mut_unchecked() = ordering as i32;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(i32::MIN, i32::MAX).await?, Ordering::Less as i32);
    assert_eq!(
        runner.run(i32::MAX, i32::MIN).await?,
        Ordering::Greater as i32
    );
    assert_eq!(runner.run(-7, -7).await?, Ordering::Equal as i32);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
