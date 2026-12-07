#![cfg(feature = "test_num_f32_partial_cmp")]

use std::cmp::Ordering;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

const NONE: i32 = i32::MAX;

test_runner! {
    name: Runner,
    inputs: {
        A: f32 as Uniform<f32>,
        B: f32 as Uniform<f32>,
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

    assert_eq!(runner.run(-7.0, 3.0).await?, Ordering::Less as i32);
    assert_eq!(runner.run(3.0, -7.0).await?, Ordering::Greater as i32);
    assert_eq!(runner.run(-2.5, -2.5).await?, Ordering::Equal as i32);
    assert_eq!(runner.run(0.0, -0.0).await?, Ordering::Equal as i32);
    assert_eq!(runner.run(f32::NAN, 1.0).await?, NONE);
    assert_eq!(runner.run(1.0, f32::NAN).await?, NONE);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
