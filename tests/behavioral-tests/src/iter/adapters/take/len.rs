#![cfg(feature = "test_iter_adapters_take_len")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use futures::FutureExt;

test_runner! {
    name: Runner,
    inputs: {
        TAKE: u32 as Uniform<u32>,
        FRONT: u32 as Uniform<u32>,
    },
    result: u32,
    shader: {
        let mut iter = core::iter::repeat(3u32).take(*TAKE as usize);

        let mut i = 0;

        while i < *FRONT {
            iter.next();
            i += 1;
        }

        unsafe {
            *RESULT.as_mut_unchecked() = iter.len() as u32;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Taking from an infinite iterator limits the length to the taken number of items.
    assert_eq!(runner.run(3, 0).await?, 3);
    // Consuming a taken item decreases the length.
    assert_eq!(runner.run(3, 1).await?, 2);
    // Consuming all taken items leaves zero length.
    assert_eq!(runner.run(3, 3).await?, 0);
    // Taking zero items results in a length of zero.
    assert_eq!(runner.run(0, 0).await?, 0);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
