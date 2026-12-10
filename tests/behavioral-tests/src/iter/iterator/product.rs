#![cfg(feature = "test_iter_iterator_product")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;

test_runner! {
    name: Runner,
    inputs: {
        PRECONSUME: u32 as Uniform<u32>,
        VALUES: [u32; 4] as Storage<[u32; 4]>,
    },
    result: u32,
    shader: {
        let mut iter = VALUES.iter().copied();
        let mut i = 0;

        while i < *PRECONSUME {
            iter.next();
            i += 1;
        }

        let product = iter.product::<u32>();

        unsafe {
            *RESULT.as_mut_unchecked() = product;
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    // Multiplies all items in the iterator.
    assert_eq!(runner.run(0, [2, 3, 4, 5]).await?, 120);

    // Only the remaining suffix contributes to the product.
    assert_eq!(runner.run(2, [2, 3, 4, 5]).await?, 20);

    // An exhausted iterator returns the multiplicative identity.
    assert_eq!(runner.run(4, [2, 3, 4, 5]).await?, 1);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
