#![cfg(feature = "test_mem_swap")]

use std::array;
use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Value {
    tag: u32,
    values: [u32; 32],
}

mod whole_struct {
    use super::*;

    test_runner! {
        name: Runner,
        inputs: {
            LEFT: u32 as Uniform<u32>,
            RIGHT: u32 as Uniform<u32>,
            VALUES: [Value; 4] as StorageMut<[Value; 4]>,
        },
        result: [Value; 4],
        shader: {
            unsafe {
                let values = VALUES.as_mut_unchecked();
                let left = &raw mut *values.get_unchecked_mut(*LEFT as usize);
                let right = &raw mut *values.get_unchecked_mut(*RIGHT as usize);

                std::mem::swap(&mut *left, &mut *right);

                *RESULT.as_mut_unchecked() = *values;
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;
        let values = array::from_fn(|i| Value {
            tag: i as u32 + 100,
            values: array::from_fn(|j| (i * 32 + j) as u32),
        });

        let (left, right) = (0, 3);
        let mut expected = values;
        expected.swap(left, right);

        assert_eq!(
            runner.run(left as u32, right as u32, values).await?,
            expected
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

mod array_field {
    use super::*;

    test_runner! {
        name: Runner,
        inputs: {
            LEFT: u32 as Uniform<u32>,
            RIGHT: u32 as Uniform<u32>,
            VALUES: [Value; 4] as StorageMut<[Value; 4]>,
        },
        result: [Value; 4],
        shader: {
            unsafe {
                let values = VALUES.as_mut_unchecked();
                let left = &raw mut *values.get_unchecked_mut(*LEFT as usize);
                let right = &raw mut *values.get_unchecked_mut(*RIGHT as usize);

                std::mem::swap(&mut (*left).values, &mut (*right).values);

                *RESULT.as_mut_unchecked() = *values;
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;
        let values = array::from_fn(|i| Value {
            tag: i as u32 + 100,
            values: array::from_fn(|j| (i * 32 + j) as u32),
        });

        let (left, right) = (0, 3);
        let mut expected = values;
        let temp = expected[left].values;
        expected[left].values = expected[right].values;
        expected[right].values = temp;

        assert_eq!(
            runner.run(left as u32, right as u32, values).await?,
            expected
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

mod scalar_field {
    use super::*;

    test_runner! {
        name: Runner,
        inputs: {
            LEFT: u32 as Uniform<u32>,
            RIGHT: u32 as Uniform<u32>,
            VALUES: [Value; 4] as StorageMut<[Value; 4]>,
        },
        result: [Value; 4],
        shader: {
            unsafe {
                let values = VALUES.as_mut_unchecked();
                let left = &raw mut *values.get_unchecked_mut(*LEFT as usize);
                let right = &raw mut *values.get_unchecked_mut(*RIGHT as usize);

                std::mem::swap(&mut (*left).tag, &mut (*right).tag);

                *RESULT.as_mut_unchecked() = *values;
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;
        let values = array::from_fn(|i| Value {
            tag: i as u32 + 100,
            values: array::from_fn(|j| (i * 32 + j) as u32),
        });

        let (left, right) = (0, 3);
        let mut expected = values;
        let temp = expected[left].tag;
        expected[left].tag = expected[right].tag;
        expected[right].tag = temp;

        assert_eq!(
            runner.run(left as u32, right as u32, values).await?,
            expected
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}
