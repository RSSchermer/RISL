#![cfg(feature = "test_option_get_or_insert_default")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;
const DEFAULT: u32 = 17;

#[gpu]
struct Value(u32);

#[gpu]
impl Default for Value {
    fn default() -> Self {
        Value(DEFAULT)
    }
}

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    returned: u32,
    stored: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        HAS_VALUE: u32 as Uniform<u32>,
        VALUE: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut option = if *HAS_VALUE != 0 {
            Some(Value(*VALUE))
        } else {
            None
        };

        let value = option.get_or_insert_default();
        let returned = value.0;

        value.0 += 1;

        let stored = match option {
            Some(value) => value.0,
            None => NONE,
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { returned, stored };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;

    assert_eq!(
        runner.run(0, 42).await?,
        Results {
            returned: DEFAULT,
            stored: DEFAULT + 1,
        }
    );
    assert_eq!(
        runner.run(1, 42).await?,
        Results {
            returned: 42,
            stored: 43,
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
