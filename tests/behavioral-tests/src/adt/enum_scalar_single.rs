#![cfg(feature = "test_adt_enum_scalar_single")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

mod signed_tag {
    use super::*;

    #[derive(Copy, Clone)]
    #[repr(i8)]
    #[gpu]
    enum SignedTag {
        Value = -7,
    }

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        tag: i32,
        equal: u32,
    }

    #[gpu]
    fn compare_tag(tag: SignedTag, value: i32) -> Results {
        let tag = tag as i32;

        Results {
            tag,
            equal: (tag == value) as u32,
        }
    }

    test_runner! {
        name: Runner,
        inputs: {
            VALUE: i32 as Uniform<i32>,
        },
        result: Results,
        shader: {
            unsafe {
                *RESULT.as_mut_unchecked() = compare_tag(SignedTag::Value, *VALUE);
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(runner.run(-7).await?, Results { tag: -7, equal: 1 });
        assert_eq!(runner.run(123).await?, Results { tag: -7, equal: 0 });

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

mod unsigned_tag {
    use super::*;

    #[derive(Copy, Clone)]
    #[repr(u8)]
    #[gpu]
    enum UnsignedTag {
        Value = 197,
    }

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        tag: u32,
        equal: u32,
    }

    #[gpu]
    fn compare_tag(tag: UnsignedTag, value: u32) -> Results {
        let tag = tag as u32;

        Results {
            tag,
            equal: (tag == value) as u32,
        }
    }

    test_runner! {
        name: Runner,
        inputs: {
            VALUE: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            unsafe {
                *RESULT.as_mut_unchecked() = compare_tag(UnsignedTag::Value, *VALUE);
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(runner.run(197).await?, Results { tag: 197, equal: 1 });
        assert_eq!(runner.run(123).await?, Results { tag: 197, equal: 0 });

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}
