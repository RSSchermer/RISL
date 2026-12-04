#![cfg(feature = "test_adt_enum_scalar_multi")]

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
        Negative = -7,
        Middle = 3,
        Positive = 42,
    }

    const REPLACEMENT: SignedTag = SignedTag::Positive;

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        previous_tag: i32,
        previous_classification: i32,
        replacement_tag: i32,
        payload: i32,
    }

    #[gpu]
    fn make_signed(index: u32) -> SignedTag {
        match index {
            0 => SignedTag::Negative,
            1 => SignedTag::Middle,
            _ => SignedTag::Positive,
        }
    }

    #[gpu]
    struct Wrapper {
        tag: SignedTag,
    }

    #[gpu]
    struct Pair {
        tag: SignedTag,
        payload: i32,
    }

    #[gpu]
    fn wrap(tag: SignedTag) -> Wrapper {
        Wrapper { tag }
    }

    #[gpu]
    fn make_pair(value: Wrapper, payload: i32) -> Pair {
        Pair {
            tag: value.tag,
            payload,
        }
    }

    #[gpu]
    fn replace(tag: &mut SignedTag, replacement: SignedTag) -> SignedTag {
        let previous = *tag;

        *tag = replacement;

        previous
    }

    #[gpu]
    fn classify(tag: SignedTag) -> i32 {
        match tag {
            SignedTag::Negative => 11,
            SignedTag::Middle => 22,
            SignedTag::Positive => 33,
        }
    }

    test_runner! {
        name: Runner,
        inputs: {
            INDEX: u32 as Uniform<u32>,
            PAYLOAD: i32 as Uniform<i32>,
        },
        result: Results,
        shader: {
            let wrapped = wrap(make_signed(*INDEX));
            let mut pair = make_pair(wrapped, *PAYLOAD);
            let previous = replace(&mut pair.tag, REPLACEMENT);

            unsafe {
                *RESULT.as_mut_unchecked() = Results {
                    previous_tag: previous as i32,
                    previous_classification: classify(previous),
                    replacement_tag: pair.tag as i32,
                    payload: pair.payload,
                };
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(
            runner.run(0, 123).await?,
            Results {
                previous_tag: -7,
                previous_classification: 11,
                replacement_tag: 42,
                payload: 123,
            }
        );
        assert_eq!(
            runner.run(1, -19).await?,
            Results {
                previous_tag: 3,
                previous_classification: 22,
                replacement_tag: 42,
                payload: -19,
            }
        );
        assert_eq!(
            runner.run(2, 5).await?,
            Results {
                previous_tag: 42,
                previous_classification: 33,
                replacement_tag: 42,
                payload: 5,
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

mod unsigned_tag {
    use super::*;

    // Specifically use a two variant enum with tags 0 and 1 for this test, to ensure such an enum
    // does not get confused with a bool
    #[derive(Copy, Clone)]
    #[repr(u8)]
    #[gpu]
    enum UnsignedTag {
        Zero = 0,
        One = 1,
    }

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        tag: u32,
        matched: u32,
        paired_bool: u32,
    }

    #[gpu]
    fn make_pair(nonzero: bool) -> (UnsignedTag, bool) {
        if nonzero {
            (UnsignedTag::One, false)
        } else {
            (UnsignedTag::Zero, true)
        }
    }

    test_runner! {
        name: Runner,
        inputs: {
            VALUE: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let pair = make_pair(*VALUE != 0);
            let matched = match pair.0 {
                UnsignedTag::Zero => 17,
                UnsignedTag::One => 29,
            };

            unsafe {
                *RESULT.as_mut_unchecked() = Results {
                    tag: pair.0 as u32,
                    matched,
                    paired_bool: pair.1 as u32,
                };
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(
            runner.run(0).await?,
            Results {
                tag: 0,
                matched: 17,
                paired_bool: 1,
            }
        );
        assert_eq!(
            runner.run(1).await?,
            Results {
                tag: 1,
                matched: 29,
                paired_bool: 0,
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}
