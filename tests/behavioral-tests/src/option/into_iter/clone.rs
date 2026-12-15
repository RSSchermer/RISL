#![cfg(feature = "test_option_into_iter_clone")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[gpu]
struct Item(u32);

#[gpu]
impl Clone for Item {
    fn clone(&self) -> Self {
        Item(self.0 + 100)
    }
}

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    original: u32,
    cloned: u32,
    original_next: u32,
    cloned_next: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        HAS_VALUE: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        PRECONSUME: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let option = if *HAS_VALUE != 0 {
            Some(Item(*VALUE))
        } else {
            None
        };

        let mut iter = option.into_iter();

        if *PRECONSUME != 0 {
            iter.next();
        }

        let mut cloned_iter = iter.clone();

        let original = match iter.next() {
            Some(value) => value.0,
            None => NONE,
        };

        let cloned = match cloned_iter.next_back() {
            Some(value) => value.0,
            None => NONE,
        };

        let original_next = match iter.next() {
            Some(value) => value.0,
            None => NONE,
        };

        let cloned_next = match cloned_iter.next_back() {
            Some(value) => value.0,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                original,
                cloned,
                original_next,
                cloned_next,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 42, 0).await?,
        Results {
            original: 42,
            cloned: 142,
            original_next: NONE,
            cloned_next: NONE,
        }
    );
    assert_eq!(
        runner.run(1, 42, 1).await?,
        Results {
            original: NONE,
            cloned: NONE,
            original_next: NONE,
            cloned_next: NONE,
        }
    );
    assert_eq!(
        runner.run(0, 7, 0).await?,
        Results {
            original: NONE,
            cloned: NONE,
            original_next: NONE,
            cloned_next: NONE,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
