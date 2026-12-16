#![cfg(feature = "test_result_iter_next_back")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    first: u32,
    second: u32,
    front: u32,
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
            Ok(*VALUE)
        } else {
            Err(*ERROR)
        };

        let mut iter = result.iter();

        if *PRECONSUME != 0 {
            iter.next();
        }

        let first = match iter.next_back() {
            Some(value) => *value,
            None => NONE,
        };

        let second = match iter.next_back() {
            Some(value) => *value,
            None => NONE,
        };

        let front = match iter.next() {
            Some(value) => *value,
            None => NONE,
        };

        let (stored_ok, stored_err) = match result {
            Ok(value) => (value, NONE),
            Err(error) => (NONE, error),
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { first, second, front, stored_ok, stored_err };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(1, 42, 7, 0).await?,
        Results {
            first: 42,
            second: NONE,
            front: NONE,
            stored_ok: 42,
            stored_err: NONE,
        }
    );
    assert_eq!(
        runner.run(1, 42, 7, 1).await?,
        Results {
            first: NONE,
            second: NONE,
            front: NONE,
            stored_ok: 42,
            stored_err: NONE,
        }
    );
    assert_eq!(
        runner.run(0, 42, 7, 0).await?,
        Results {
            first: NONE,
            second: NONE,
            front: NONE,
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
