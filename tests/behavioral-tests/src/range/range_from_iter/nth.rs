#![cfg(feature = "test_range_range_from_iter_nth")]

use core::range::RangeFrom;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    nth: u32,
    next: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        START: u32 as Uniform<u32>,
        N: u32 as Uniform<u32>,
        PRECONSUME: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut iter = RangeFrom { start: *START }.into_iter();
        let mut i = 0;

        while i < *PRECONSUME {
            iter.next();
            i += 1;
        }

        let nth = match iter.nth(*N as usize) {
            Some(value) => value,
            None => NONE,
        };
        let next = match iter.next() {
            Some(value) => value,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { nth, next };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(runner.run(2, 0, 0).await?, Results { nth: 2, next: 3 });
    assert_eq!(runner.run(2, 3, 0).await?, Results { nth: 5, next: 6 });
    assert_eq!(runner.run(2, 2, 1).await?, Results { nth: 5, next: 6 });

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
