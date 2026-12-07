#![cfg(feature = "test_adt_enum_scalar_constants")]

use std::error::Error;

use behavioral_tests_macros::test_runner;
use empa::abi;
use futures::FutureExt;
use risl::gpu;

#[derive(Copy, Clone)]
#[repr(i8)]
#[gpu]
enum SignedByte {
    Minimum = -128,
    Negative = -7,
    Positive = 42,
}

#[derive(Copy, Clone)]
#[repr(u8)]
#[gpu]
enum UnsignedByte {
    HighBit = 0x80,
    Maximum = 0xff,
}

mod struct_fields {
    use super::*;

    #[derive(Copy, Clone)]
    #[repr(i16)]
    #[gpu]
    enum SignedHalfword {
        Minimum = -32768,
        Negative = -300,
    }

    #[derive(Copy, Clone)]
    #[repr(u16)]
    #[gpu]
    enum UnsignedHalfword {
        HighBit = 0x8001,
        Maximum = 0xffff,
    }

    // Keep the native tags adjacent so a four-byte read includes neighboring fields.
    #[repr(C)]
    #[gpu]
    struct Tags {
        signed_byte: SignedByte,
        unsigned_byte: UnsignedByte,
        signed_halfword: SignedHalfword,
        unsigned_halfword: UnsignedHalfword,
    }

    const FIRST: Tags = Tags {
        signed_byte: SignedByte::Negative,
        unsigned_byte: UnsignedByte::HighBit,
        signed_halfword: SignedHalfword::Negative,
        unsigned_halfword: UnsignedHalfword::HighBit,
    };
    const SECOND: Tags = Tags {
        signed_byte: SignedByte::Minimum,
        unsigned_byte: UnsignedByte::Maximum,
        signed_halfword: SignedHalfword::Minimum,
        unsigned_halfword: UnsignedHalfword::Maximum,
    };

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        signed_byte: i32,
        unsigned_byte: u32,
        signed_halfword: i32,
        unsigned_halfword: u32,
    }

    test_runner! {
        name: Runner,
        inputs: {
            SELECT_SECOND: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let tags = if *SELECT_SECOND != 0 { &SECOND } else { &FIRST };

            unsafe {
                *RESULT.as_mut_unchecked() = Results {
                    signed_byte: tags.signed_byte as i32,
                    unsigned_byte: tags.unsigned_byte as u32,
                    signed_halfword: tags.signed_halfword as i32,
                    unsigned_halfword: tags.unsigned_halfword as u32,
                };
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(
            runner.run(0).await?,
            Results {
                signed_byte: -7,
                unsigned_byte: 128,
                signed_halfword: -300,
                unsigned_halfword: 32769,
            }
        );
        assert_eq!(
            runner.run(1).await?,
            Results {
                signed_byte: -128,
                unsigned_byte: 255,
                signed_halfword: -32768,
                unsigned_halfword: 65535,
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

mod array_elements {
    use super::*;

    const NONE: i32 = i32::MAX;

    #[repr(C)]
    #[gpu]
    struct Entry {
        tag: Option<SignedByte>,
        marker: UnsignedByte,
    }

    const TAGS: [SignedByte; 3] = [
        SignedByte::Negative,
        SignedByte::Positive,
        SignedByte::Minimum,
    ];
    const ENTRIES: [Entry; 3] = [
        Entry {
            tag: Some(SignedByte::Negative),
            marker: UnsignedByte::HighBit,
        },
        Entry {
            tag: None,
            marker: UnsignedByte::Maximum,
        },
        Entry {
            tag: Some(SignedByte::Minimum),
            marker: UnsignedByte::HighBit,
        },
    ];

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        array_tag: i32,
        optional_tag: i32,
        marker: u32,
    }

    test_runner! {
        name: Runner,
        inputs: {
            INDEX: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let index = (*INDEX % 3) as usize;
            let tags = &TAGS;
            let entries = &ENTRIES;
            let tag = unsafe { *tags.get_unchecked(index) };
            let entry = unsafe { entries.get_unchecked(index) };
            let optional_tag = match entry.tag {
                Some(tag) => tag as i32,
                None => NONE,
            };

            unsafe {
                *RESULT.as_mut_unchecked() = Results {
                    array_tag: tag as i32,
                    optional_tag,
                    marker: entry.marker as u32,
                };
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(
            runner.run(0).await?,
            Results {
                array_tag: -7,
                optional_tag: -7,
                marker: 128,
            }
        );
        assert_eq!(
            runner.run(1).await?,
            Results {
                array_tag: 42,
                optional_tag: NONE,
                marker: 255,
            }
        );
        assert_eq!(
            runner.run(2).await?,
            Results {
                array_tag: -128,
                optional_tag: -128,
                marker: 128,
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}
