#![cfg(feature = "test_option_product")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    is_some: u32,
    value: f32,
    calls: u32,
}

test_runner! {
    name: Runner,
    inputs: {
        VALUES: [f32; 3] as Storage<[f32; 3]>,
        LEN: u32 as Uniform<u32>,
        NONE_AT: u32 as Uniform<u32>,
    },
    result: Results,
    shader: {
        let mut calls = 0;

        let product: Option<f32> = VALUES.iter().take(*LEN as usize).map(|value| {
            let index = calls;

            calls += 1;

            if index == *NONE_AT { None } else { Some(*value) }
        }).product();

        let (is_some, value) = match product {
            Some(value) => (1, value),
            None => (0, 0.0),
        };

        unsafe {
            *RESULT.as_mut_unchecked() = Results { is_some, value, calls };
        }
    },
}

async fn run() -> Result<(), Box<dyn Error>> {
    let runner = Runner::init().await?;
    let values = [2.0, 3.0, 4.0];

    assert_eq!(
        runner.run(&values, 0, NONE).await?,
        Results {
            is_some: 1,
            value: 1.0,
            calls: 0
        }
    );
    assert_eq!(
        runner.run(&values, 3, NONE).await?,
        Results {
            is_some: 1,
            value: 24.0,
            calls: 3
        }
    );
    assert_eq!(
        runner.run(&values, 3, 1).await?,
        Results {
            is_some: 0,
            value: 0.0,
            calls: 2
        }
    );

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run().map(|res| res.unwrap()));
}
