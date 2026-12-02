#![cfg(feature = "test_iter_adapters_zip_next")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    a_values: [u32; 5],
    b_values: [u32; 5],
}

test_runner! {
    name: Runner,
    inputs: {
        A: [u32] as Storage<[u32]>,
        B: [u32] as Storage<[u32]>,
        A_LEN: u32 as Uniform<u32>,
        B_LEN: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let a = unsafe { A.get_unchecked(..(*A_LEN as usize)) };
        let b = unsafe { B.get_unchecked(..(*B_LEN as usize)) };
        let mut iter = a.iter().zip(b.iter());

        unsafe {
            let result = RESULT.as_mut_unchecked();

            let mut i = 0;

            while i < 5 {
                let (a, b) = match iter.next() {
                    Some((a, b)) => (*a, *b),
                    None => (NONE, NONE),
                };

                *result.a_values.get_unchecked_mut(i) = a;
                *result.b_values.get_unchecked_mut(i) = b;

                i += 1;
            }
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let a: &[u32] = &[1, 2, 3];
    let b: &[u32] = &[4, 5, 6];

    // Equal-length slices yield corresponding items in order, followed by repeated None.
    assert_eq!(
        runner.run(a, b, 3, 3).await?,
        Results {
            a_values: [1, 2, 3, NONE, NONE],
            b_values: [4, 5, 6, NONE, NONE],
        }
    );
    // The left slice limits the number of pairs when it is shorter.
    assert_eq!(
        runner.run(a, b, 2, 3).await?,
        Results {
            a_values: [1, 2, NONE, NONE, NONE],
            b_values: [4, 5, NONE, NONE, NONE],
        }
    );
    // The right slice limits the number of pairs when it is shorter.
    assert_eq!(
        runner.run(a, b, 3, 2).await?,
        Results {
            a_values: [1, 2, NONE, NONE, NONE],
            b_values: [4, 5, NONE, NONE, NONE],
        }
    );
    // An empty left slice produces no pairs.
    assert_eq!(
        runner.run(a, b, 0, 3).await?,
        Results {
            a_values: [NONE, NONE, NONE, NONE, NONE],
            b_values: [NONE, NONE, NONE, NONE, NONE],
        }
    );
    // An empty right slice produces no pairs.
    assert_eq!(
        runner.run(a, b, 3, 0).await?,
        Results {
            a_values: [NONE, NONE, NONE, NONE, NONE],
            b_values: [NONE, NONE, NONE, NONE, NONE],
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
