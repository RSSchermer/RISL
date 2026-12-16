#![cfg(feature = "test_result_iter_clone")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[gpu]
struct Value(u32);

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    original: u32,
    cloned: u32,
    original_next: u32,
    cloned_next: u32,
    stored_ok: u32,
    stored_err: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        IS_OK: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
        ERROR: u32 as Uniform<u32>,
        PRECONSUME: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let result = if *IS_OK != 0 {
            Ok(Value(*VALUE))
        } else {
            Err(*ERROR)
        };

        let mut iter = result.iter();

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

        let (stored_ok, stored_err) = match result {
            Ok(value) => (value.0, NONE),
            Err(error) => (NONE, error),
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results {
                original,
                cloned,
                original_next,
                cloned_next,
                stored_ok,
                stored_err,
            };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 42, 7, 0).await?,
        Results {
            original: 42,
            cloned: 42,
            original_next: NONE,
            cloned_next: NONE,
            stored_ok: 42,
            stored_err: NONE,
        }
    );
    assert_eq!(
        runner.run(1, 42, 7, 1).await?,
        Results {
            original: NONE,
            cloned: NONE,
            original_next: NONE,
            cloned_next: NONE,
            stored_ok: 42,
            stored_err: NONE,
        }
    );
    assert_eq!(
        runner.run(0, 42, 7, 0).await?,
        Results {
            original: NONE,
            cloned: NONE,
            original_next: NONE,
            cloned_next: NONE,
            stored_ok: NONE,
            stored_err: 7,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
