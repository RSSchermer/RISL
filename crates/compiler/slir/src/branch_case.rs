use std::fmt;
use std::num::TryFromIntError;

use serde::{Deserialize, Serialize};

use crate::ty::{EnumDiscriminant, Int, IntSize};

/// A branch case encoded as the zero-extended bit pattern of an integer.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Debug)]
pub struct BranchCase(u128);

impl BranchCase {
    /// Decode a signed case of `source_size`, checking that it fits an `i32`.
    pub fn decode_i32(self, source_size: IntSize) -> Result<i32, TryFromIntError> {
        match source_size {
            IntSize::I8 => i8::try_from(self).map(i32::from),
            IntSize::I16 => i16::try_from(self).map(i32::from),
            IntSize::I32 => i32::try_from(self),
            IntSize::I64 => i32::try_from(i64::try_from(self)?),
            IntSize::I128 => i32::try_from(i128::from(self)),
        }
    }

    /// Decode an unsigned case of `source_size`, checking that it fits a `u32`.
    pub fn decode_u32(self, source_size: IntSize) -> Result<u32, TryFromIntError> {
        match source_size {
            IntSize::I8 => u8::try_from(self).map(u32::from),
            IntSize::I16 => u16::try_from(self).map(u32::from),
            IntSize::I32 | IntSize::I64 | IntSize::I128 => u32::try_from(self),
        }
    }

    /// Attempt to re-encode a case as a 32-bit case, preserving the source signedness.
    pub fn try_cast_normalized(self, source_encoding: Int) -> Result<Self, TryFromIntError> {
        if source_encoding.signed {
            self.try_cast_i32(source_encoding.size)
        } else {
            self.try_cast_u32(source_encoding.size)
        }
    }

    /// Attempt to re-encode a signed case of `source_size` as an `i32` case.
    pub fn try_cast_i32(self, source_size: IntSize) -> Result<Self, TryFromIntError> {
        self.decode_i32(source_size).map(Self::from)
    }

    /// Attempt to re-encode an unsigned case of `source_size` as a `u32` case.
    pub fn try_cast_u32(self, source_size: IntSize) -> Result<Self, TryFromIntError> {
        self.decode_u32(source_size).map(Self::from)
    }

    /// Interpret a case as a discriminant, validating its width and preserving its encoded bits.
    pub fn try_cast_discriminant(self, encoding: Int) -> Result<EnumDiscriminant, TryFromIntError> {
        let value = match encoding.size {
            IntSize::I8 => u128::from(u8::try_from(self)?),
            IntSize::I16 => u128::from(u16::try_from(self)?),
            IntSize::I32 => u128::from(u32::try_from(self)?),
            IntSize::I64 => u128::from(u64::try_from(self)?),
            IntSize::I128 => u128::from(self),
        };

        Ok(EnumDiscriminant {
            value,
            ty: encoding,
        })
    }
}

impl fmt::Display for BranchCase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

macro_rules! impl_narrow_integer_conversions {
    ($signed:ty, $unsigned:ty) => {
        impl From<$signed> for BranchCase {
            fn from(value: $signed) -> Self {
                Self(value as $unsigned as u128)
            }
        }

        impl From<$unsigned> for BranchCase {
            fn from(value: $unsigned) -> Self {
                Self(value as u128)
            }
        }

        impl TryFrom<BranchCase> for $signed {
            type Error = TryFromIntError;

            fn try_from(value: BranchCase) -> Result<Self, Self::Error> {
                Ok(<$unsigned>::try_from(value.0)? as $signed)
            }
        }

        impl TryFrom<BranchCase> for $unsigned {
            type Error = TryFromIntError;

            fn try_from(value: BranchCase) -> Result<Self, Self::Error> {
                <$unsigned>::try_from(value.0)
            }
        }
    };
}

impl_narrow_integer_conversions!(i8, u8);
impl_narrow_integer_conversions!(i16, u16);
impl_narrow_integer_conversions!(i32, u32);
impl_narrow_integer_conversions!(i64, u64);

impl From<i128> for BranchCase {
    fn from(value: i128) -> Self {
        Self(value as u128)
    }
}

impl From<u128> for BranchCase {
    fn from(value: u128) -> Self {
        Self(value)
    }
}

impl From<BranchCase> for i128 {
    fn from(value: BranchCase) -> Self {
        value.0 as i128
    }
}

impl From<BranchCase> for u128 {
    fn from(value: BranchCase) -> Self {
        value.0
    }
}

#[cfg(test)]
mod tests {
    use super::BranchCase;
    use crate::ty::{EnumDiscriminant, Int, IntSize};

    #[test]
    fn display_case_as_unsigned_decimal() {
        assert_eq!(BranchCase::from(-1i8).to_string(), "255");
        assert_eq!(
            BranchCase::from(u128::MAX).to_string(),
            u128::MAX.to_string()
        );
    }

    #[test]
    fn serialized_case_matches_u128() {
        let config = bincode::config::standard();

        for value in [0u128, 255, u128::MAX] {
            let case = BranchCase::from(value);
            let serialized = bincode::serde::encode_to_vec(case, config).unwrap();

            assert_eq!(
                serialized,
                bincode::serde::encode_to_vec(value, config).unwrap()
            );
            assert_eq!(
                bincode::serde::decode_from_slice::<BranchCase, _>(&serialized, config)
                    .unwrap()
                    .0,
                case
            );
        }
    }

    #[test]
    fn decode_cases_using_source_width() {
        let case = BranchCase::from(-7i8);

        assert_eq!(case.decode_i32(IntSize::I8), Ok(-7));
        assert_eq!(case.decode_i32(IntSize::I16), Ok(249));
        assert_eq!(case.decode_u32(IntSize::I8), Ok(249));
        assert_eq!(
            BranchCase::from(i16::MIN).decode_i32(IntSize::I16),
            Ok(-32768)
        );
        assert_eq!(BranchCase::from(-7i64).decode_i32(IntSize::I64), Ok(-7));
        assert_eq!(BranchCase::from(-7i128).decode_i32(IntSize::I128), Ok(-7));
        assert_eq!(
            BranchCase::from(u16::MAX).decode_u32(IntSize::I16),
            Ok(65535)
        );
        assert!(BranchCase::from(256u32).decode_i32(IntSize::I8).is_err());
        assert!(BranchCase::from(256u32).decode_u32(IntSize::I8).is_err());
        assert!(BranchCase::from(65536u32).decode_u32(IntSize::I16).is_err());
        assert!(
            BranchCase::from(i32::MAX as i64 + 1)
                .decode_i32(IntSize::I64)
                .is_err()
        );
        assert!(
            BranchCase::from(u32::MAX as u128 + 1)
                .decode_u32(IntSize::I128)
                .is_err()
        );
    }

    #[test]
    fn cast_signed_cases_to_i32_encoding() {
        assert_eq!(
            BranchCase::from(-1i8).try_cast_i32(IntSize::I8),
            Ok(BranchCase::from(-1i32))
        );
        assert_eq!(
            BranchCase::from(-1i16).try_cast_i32(IntSize::I16),
            Ok(BranchCase::from(-1i32))
        );
        assert_eq!(
            BranchCase::from(-1i32).try_cast_i32(IntSize::I32),
            Ok(BranchCase::from(-1i32))
        );
        assert_eq!(
            BranchCase::from(-1i64).try_cast_i32(IntSize::I64),
            Ok(BranchCase::from(-1i32))
        );
        assert_eq!(
            BranchCase::from(-1i128).try_cast_i32(IntSize::I128),
            Ok(BranchCase::from(-1i32))
        );
        assert_eq!(
            BranchCase::from(i16::MIN).try_cast_i32(IntSize::I16),
            Ok(BranchCase::from(i16::MIN as i32))
        );
        assert_eq!(
            BranchCase::from(i32::MIN as i64).try_cast_i32(IntSize::I64),
            Ok(BranchCase::from(i32::MIN))
        );
        assert_eq!(
            BranchCase::from(i32::MAX as i128).try_cast_i32(IntSize::I128),
            Ok(BranchCase::from(i32::MAX))
        );
        assert!(
            BranchCase::from(i32::MIN as i128 - 1)
                .try_cast_i32(IntSize::I128)
                .is_err()
        );
    }

    #[test]
    fn cast_unsigned_cases_reject_invalid_source_width() {
        assert!(BranchCase::from(256u32).try_cast_u32(IntSize::I8).is_err());
        assert!(
            BranchCase::from(65536u32)
                .try_cast_u32(IntSize::I16)
                .is_err()
        );
    }

    #[test]
    fn cast_unsigned_cases_to_u32_encoding() {
        assert_eq!(
            BranchCase::from(0u32).try_cast_u32(IntSize::I8),
            Ok(BranchCase::from(0u32))
        );
        assert_eq!(
            BranchCase::from(1u32).try_cast_u32(IntSize::I16),
            Ok(BranchCase::from(1u32))
        );
        for (size, value) in [
            (IntSize::I8, u8::MAX as u32),
            (IntSize::I16, u16::MAX as u32),
            (IntSize::I32, u32::MAX),
            (IntSize::I64, u32::MAX),
            (IntSize::I128, u32::MAX),
        ] {
            assert_eq!(
                BranchCase::from(value).try_cast_u32(size),
                Ok(BranchCase::from(value))
            );
        }
        for size in [IntSize::I32, IntSize::I64, IntSize::I128] {
            assert!(
                BranchCase::from(u32::MAX as u128 + 1)
                    .try_cast_u32(size)
                    .is_err()
            );
        }
    }

    #[test]
    fn cast_cases_using_source_encoding() {
        let case = BranchCase::from(-7i8);

        assert_eq!(
            case.try_cast_normalized(Int {
                size: IntSize::I8,
                signed: true
            }),
            Ok(BranchCase::from(-7i32))
        );
        assert_eq!(
            case.try_cast_normalized(Int {
                size: IntSize::I8,
                signed: false
            }),
            Ok(BranchCase::from(249u32))
        );
        for signed in [true, false] {
            assert!(
                BranchCase::from(256u32)
                    .try_cast_normalized(Int {
                        size: IntSize::I8,
                        signed
                    })
                    .is_err()
            );
            assert!(
                BranchCase::from(u32::MAX as u64 + 1)
                    .try_cast_normalized(Int {
                        size: IntSize::I64,
                        signed
                    })
                    .is_err()
            );
        }
    }
}
