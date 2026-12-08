use super::{AbstractBool, AbstractI32, AbstractU32};
use crate::ty::{EnumDiscriminant, Int, IntSize, Type};

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum DiscriminantValue {
    Signed(AbstractI32),
    Unsigned(AbstractU32),
}

fn signed_range(encoding: Int) -> AbstractI32 {
    let interval = match encoding.size {
        IntSize::I8 => i32::from(i8::MIN)..=i32::from(i8::MAX),
        IntSize::I16 => i32::from(i16::MIN)..=i32::from(i16::MAX),
        IntSize::I32 => i32::MIN..=i32::MAX,
        _ => panic!("discriminant widths greater than 32 bits are not supported"),
    };

    AbstractI32::from_intervals([interval])
}

fn unsigned_range(encoding: Int) -> AbstractU32 {
    encoding.assert_supported_discriminant();

    AbstractU32::from_intervals([0..=encoding.size.mask() as u32])
}

/// A (possibly constrained) enum discriminant value.
///
/// See also [AbstractValue](super::AbstractValue).
///
/// The value is represented by a set of non-overlapping, non-adjacent inclusive intervals in
/// increasing order, retaining the discriminant's native width and signedness. Signed encodings
/// use signed integer intervals and unsigned encodings use unsigned integer intervals. An empty
/// set is the "bottom" value and an interval spanning the native encoding's full range is the
/// "top" value. At most [MAX_INTEGER_INTERVALS](super::MAX_INTEGER_INTERVALS) intervals are
/// retained.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct AbstractDiscriminant {
    encoding: Int,
    value: DiscriminantValue,
}

impl AbstractDiscriminant {
    /// Returns the encoding of this discriminant.
    pub fn encoding(&self) -> Int {
        self.encoding
    }

    /// Returns the discriminant type.
    pub fn ty(&self) -> Type {
        self.encoding.to_discriminant()
    }

    /// Returns a new unconstrained "top" value with the given native encoding.
    pub fn top(encoding: Int) -> Self {
        if encoding.signed {
            Self::from_abstract_i32(encoding, signed_range(encoding))
        } else {
            Self::from_abstract_u32(encoding, unsigned_range(encoding))
        }
    }

    /// Returns a new impossible "bottom" value with the given native encoding.
    pub fn bottom(encoding: Int) -> Self {
        if encoding.signed {
            Self::from_abstract_i32(encoding, AbstractI32::bottom())
        } else {
            Self::from_abstract_u32(encoding, AbstractU32::bottom())
        }
    }

    /// Returns a new abstract value constrained to exactly the given `value`.
    pub fn from_constant(value: EnumDiscriminant) -> Self {
        if value.ty.signed {
            Self::from_abstract_i32(value.ty, AbstractI32::from_constant(value.to_i32()))
        } else {
            Self::from_abstract_u32(value.ty, AbstractU32::from_constant(value.to_u32()))
        }
    }

    /// Returns a new abstract value constrained by the result of its conversion to `i32`.
    ///
    /// Values outside the native encoding's range are excluded, not truncated to the native width.
    pub fn from_abstract_i32(encoding: Int, value: AbstractI32) -> Self {
        if encoding.signed {
            Self {
                encoding,
                value: DiscriminantValue::Signed(value.refine(&signed_range(encoding))),
            }
        } else {
            Self::from_abstract_u32(encoding, value.to_abstract_u32())
        }
    }

    /// Returns a new abstract value constrained by the result of its conversion to `u32`.
    ///
    /// Signed encodings interpret the result as sign-extended 32-bit patterns. Values outside the
    /// native encoding's range are excluded, not truncated to the native width.
    pub fn from_abstract_u32(encoding: Int, value: AbstractU32) -> Self {
        if encoding.signed {
            Self::from_abstract_i32(encoding, value.to_abstract_i32())
        } else {
            Self {
                encoding,
                value: DiscriminantValue::Unsigned(value.refine(&unsigned_range(encoding))),
            }
        }
    }

    /// Returns the abstract signed integer value of this discriminant.
    ///
    /// Signed values are sign-extended and unsigned values are zero-extended to 32 bits. The
    /// resulting bit patterns are interpreted as signed integers.
    pub fn to_abstract_i32(&self) -> AbstractI32 {
        match &self.value {
            DiscriminantValue::Signed(value) => value.clone(),
            DiscriminantValue::Unsigned(value) => value.to_abstract_i32(),
        }
    }

    /// Returns the abstract unsigned integer value of this discriminant.
    ///
    /// Signed values are sign-extended and unsigned values are zero-extended to 32 bits. The
    /// resulting bit patterns are interpreted as unsigned integers.
    pub fn to_abstract_u32(&self) -> AbstractU32 {
        match &self.value {
            DiscriminantValue::Signed(value) => value.to_abstract_u32(),
            DiscriminantValue::Unsigned(value) => value.clone(),
        }
    }

    /// Returns the constrained value if this abstract value represents exactly one value, `None`
    /// otherwise.
    pub fn to_singleton(&self) -> Option<EnumDiscriminant> {
        let value = match &self.value {
            DiscriminantValue::Signed(value) => value.to_singleton().map(|value| value as u128),
            DiscriminantValue::Unsigned(value) => value.to_singleton().map(u128::from),
        }?;

        Some(EnumDiscriminant {
            value: value & self.encoding.size.mask(),
            ty: self.encoding,
        })
    }

    /// Returns whether the value is an unconstrained "top" value.
    ///
    /// See also [AbstractValue::is_top](super::AbstractValue::is_top).
    pub fn is_top(&self) -> bool {
        match &self.value {
            DiscriminantValue::Signed(value) => *value == signed_range(self.encoding),
            DiscriminantValue::Unsigned(value) => *value == unsigned_range(self.encoding),
        }
    }

    /// Returns whether the value is an impossible "bottom" value.
    ///
    /// See also [AbstractValue::is_bottom](super::AbstractValue::is_bottom).
    pub fn is_bottom(&self) -> bool {
        match &self.value {
            DiscriminantValue::Signed(value) => value.is_bottom(),
            DiscriminantValue::Unsigned(value) => value.is_bottom(),
        }
    }

    /// Returns `true` if this abstract value's constraints are compatible with `constant`, `false`
    /// otherwise. Different encodings never match.
    ///
    /// See also [AbstractValue::contains](super::AbstractValue::contains).
    pub fn contains(&self, constant: EnumDiscriminant) -> bool {
        if self.encoding != constant.ty {
            return false;
        }

        match &self.value {
            DiscriminantValue::Signed(value) => value.contains(constant.to_i32()),
            DiscriminantValue::Unsigned(value) => value.contains(constant.to_u32()),
        }
    }

    /// Returns a new abstract value representing at least the union of `self` and `other`.
    ///
    /// A union requiring more than [MAX_INTEGER_INTERVALS](super::MAX_INTEGER_INTERVALS) intervals
    /// conservatively widens to "top" within the native encoding's range.
    ///
    /// See also [AbstractValue::join](super::AbstractValue::join).
    ///
    /// # Panics
    ///
    /// Panics if the discriminant encodings of `self` and `other` differ.
    pub fn join(&self, other: &Self) -> Self {
        assert_eq!(
            self.encoding, other.encoding,
            "discriminant encodings must match"
        );

        match (&self.value, &other.value) {
            (DiscriminantValue::Signed(left), DiscriminantValue::Signed(right)) => {
                Self::from_abstract_i32(self.encoding, left.join(right))
            }
            (DiscriminantValue::Unsigned(left), DiscriminantValue::Unsigned(right)) => {
                Self::from_abstract_u32(self.encoding, left.join(right))
            }
            _ => unreachable!("equal encodings have matching interval kinds"),
        }
    }

    /// Returns a new abstract value approximating the intersection of `self` and `other`.
    ///
    /// If the exact intersection would require more than
    /// [MAX_INTEGER_INTERVALS](super::MAX_INTEGER_INTERVALS) intervals, `self` is retained as a
    /// conservative approximation. This operation is therefore not generally commutative.
    ///
    /// See also [AbstractValue::refine](super::AbstractValue::refine).
    ///
    /// # Panics
    ///
    /// Panics if the discriminant encodings of `self` and `other` differ.
    pub fn refine(&self, other: &Self) -> Self {
        assert_eq!(
            self.encoding, other.encoding,
            "discriminant encodings must match"
        );

        match (&self.value, &other.value) {
            (DiscriminantValue::Signed(left), DiscriminantValue::Signed(right)) => {
                Self::from_abstract_i32(self.encoding, left.refine(right))
            }
            (DiscriminantValue::Unsigned(left), DiscriminantValue::Unsigned(right)) => {
                Self::from_abstract_u32(self.encoding, left.refine(right))
            }
            _ => unreachable!("equal encodings have matching interval kinds"),
        }
    }

    /// Returns `true` if there is no overlap between value sets representable by both operands,
    /// `false` otherwise.
    ///
    /// See also [AbstractValue::is_disjoint](super::AbstractValue::is_disjoint).
    ///
    /// # Panics
    ///
    /// Panics if the discriminant encodings of `self` and `other` differ.
    pub fn is_disjoint(&self, other: &Self) -> bool {
        assert_eq!(
            self.encoding, other.encoding,
            "discriminant encodings must match"
        );

        match (&self.value, &other.value) {
            (DiscriminantValue::Signed(left), DiscriminantValue::Signed(right)) => {
                left.is_disjoint(right)
            }
            (DiscriminantValue::Unsigned(left), DiscriminantValue::Unsigned(right)) => {
                left.is_disjoint(right)
            }
            _ => unreachable!("equal encodings have matching interval kinds"),
        }
    }

    /// Returns `true` if the value set representable by `self` is a subset of the value set
    /// representable by `other`, `false` otherwise.
    ///
    /// See also [AbstractValue::is_subset](super::AbstractValue::is_subset).
    ///
    /// # Panics
    ///
    /// Panics if the discriminant encodings of `self` and `other` differ.
    pub fn is_subset(&self, other: &Self) -> bool {
        assert_eq!(
            self.encoding, other.encoding,
            "discriminant encodings must match"
        );

        match (&self.value, &other.value) {
            (DiscriminantValue::Signed(left), DiscriminantValue::Signed(right)) => {
                left.is_subset(right)
            }
            (DiscriminantValue::Unsigned(left), DiscriminantValue::Unsigned(right)) => {
                left.is_subset(right)
            }
            _ => unreachable!("equal encodings have matching interval kinds"),
        }
    }

    /// Returns the abstract result of comparing this value equal to `other`.
    ///
    /// # Panics
    ///
    /// Panics if the discriminant encodings of `self` and `other` differ.
    pub fn abstract_eq(&self, other: &Self) -> AbstractBool {
        assert_eq!(
            self.encoding, other.encoding,
            "discriminant encodings must match"
        );

        match (&self.value, &other.value) {
            (DiscriminantValue::Signed(left), DiscriminantValue::Signed(right)) => {
                left.abstract_eq(right)
            }
            (DiscriminantValue::Unsigned(left), DiscriminantValue::Unsigned(right)) => {
                left.abstract_eq(right)
            }
            _ => unreachable!("equal encodings have matching interval kinds"),
        }
    }

    /// Returns the operand constraints implied by `res` being the result of comparing this value
    /// equal to `other`.
    ///
    /// The constraints returned include the prior constraints on the operands, not just the
    /// additional constraints implied by the result.
    ///
    /// Returns `("bottom", "bottom")` if the abstract inverse evaluation produced a contradiction.
    ///
    /// # Panics
    ///
    /// Panics if the discriminant encodings of `self` and `other` differ.
    pub fn abstract_eq_inv(&self, other: &Self, res: &AbstractBool) -> (Self, Self) {
        assert_eq!(
            self.encoding, other.encoding,
            "discriminant encodings must match"
        );

        match (&self.value, &other.value) {
            (DiscriminantValue::Signed(left), DiscriminantValue::Signed(right)) => {
                let (left, right) = left.abstract_eq_inv(right, res);

                (
                    Self::from_abstract_i32(self.encoding, left),
                    Self::from_abstract_i32(self.encoding, right),
                )
            }
            (DiscriminantValue::Unsigned(left), DiscriminantValue::Unsigned(right)) => {
                let (left, right) = left.abstract_eq_inv(right, res);

                (
                    Self::from_abstract_u32(self.encoding, left),
                    Self::from_abstract_u32(self.encoding, right),
                )
            }
            _ => unreachable!("equal encodings have matching interval kinds"),
        }
    }

    /// Returns the abstract result of comparing this value not equal to `other`.
    ///
    /// # Panics
    ///
    /// Panics if the discriminant encodings of `self` and `other` differ.
    pub fn abstract_not_eq(&self, other: &Self) -> AbstractBool {
        self.abstract_eq(other).abstract_not()
    }

    /// Returns the operand constraints implied by `res` being the result of comparing this value
    /// not equal to `other`.
    ///
    /// The constraints returned include the prior constraints on the operands, not just the
    /// additional constraints implied by the result.
    ///
    /// Returns `("bottom", "bottom")` if the abstract inverse evaluation produced a contradiction.
    ///
    /// # Panics
    ///
    /// Panics if the discriminant encodings of `self` and `other` differ.
    pub fn abstract_not_eq_inv(&self, other: &Self, res: &AbstractBool) -> (Self, Self) {
        self.abstract_eq_inv(other, &res.abstract_not())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ty::{
        TY_DISCRIMINANT_I8, TY_DISCRIMINANT_I16, TY_DISCRIMINANT_I32, TY_DISCRIMINANT_U8,
        TY_DISCRIMINANT_U16, TY_DISCRIMINANT_U32,
    };

    const I8: Int = Int {
        size: IntSize::I8,
        signed: true,
    };
    const U8: Int = Int {
        size: IntSize::I8,
        signed: false,
    };
    const I16: Int = Int {
        size: IntSize::I16,
        signed: true,
    };
    const U16: Int = Int {
        size: IntSize::I16,
        signed: false,
    };

    #[test]
    fn ty() {
        assert_eq!(AbstractDiscriminant::top(I8).ty(), TY_DISCRIMINANT_I8);
        assert_eq!(AbstractDiscriminant::top(U8).ty(), TY_DISCRIMINANT_U8);
        assert_eq!(AbstractDiscriminant::top(I16).ty(), TY_DISCRIMINANT_I16);
        assert_eq!(AbstractDiscriminant::top(U16).ty(), TY_DISCRIMINANT_U16);
        assert_eq!(
            AbstractDiscriminant::top(Int::I32).ty(),
            TY_DISCRIMINANT_I32
        );
        assert_eq!(
            AbstractDiscriminant::top(Int::U32).ty(),
            TY_DISCRIMINANT_U32
        );
    }

    #[test]
    fn top() {
        assert_eq!(
            AbstractDiscriminant::top(I8),
            AbstractDiscriminant {
                encoding: I8,
                value: DiscriminantValue::Signed(AbstractI32::from_intervals([-128..=127])),
            }
        );
        assert_eq!(
            AbstractDiscriminant::top(U8),
            AbstractDiscriminant {
                encoding: U8,
                value: DiscriminantValue::Unsigned(AbstractU32::from_intervals([0..=255])),
            }
        );
        assert_eq!(
            AbstractDiscriminant::top(I16),
            AbstractDiscriminant {
                encoding: I16,
                value: DiscriminantValue::Signed(AbstractI32::from_intervals([-32768..=32767])),
            }
        );
        assert_eq!(
            AbstractDiscriminant::top(U16),
            AbstractDiscriminant {
                encoding: U16,
                value: DiscriminantValue::Unsigned(AbstractU32::from_intervals([0..=65535])),
            }
        );
        assert_eq!(
            AbstractDiscriminant::top(Int::I32),
            AbstractDiscriminant {
                encoding: Int::I32,
                value: DiscriminantValue::Signed(AbstractI32::top()),
            }
        );
        assert_eq!(
            AbstractDiscriminant::top(Int::U32),
            AbstractDiscriminant {
                encoding: Int::U32,
                value: DiscriminantValue::Unsigned(AbstractU32::top()),
            }
        );
    }

    #[test]
    fn bottom() {
        assert_eq!(
            AbstractDiscriminant::bottom(I8),
            AbstractDiscriminant {
                encoding: I8,
                value: DiscriminantValue::Signed(AbstractI32::bottom()),
            }
        );
        assert_eq!(
            AbstractDiscriminant::bottom(U8),
            AbstractDiscriminant {
                encoding: U8,
                value: DiscriminantValue::Unsigned(AbstractU32::bottom()),
            }
        );
    }

    #[test]
    fn from_constant() {
        assert_eq!(
            AbstractDiscriminant::from_constant(EnumDiscriminant { value: 252, ty: I8 }),
            AbstractDiscriminant {
                encoding: I8,
                value: DiscriminantValue::Signed(AbstractI32::from_constant(-4)),
            }
        );
        assert_eq!(
            AbstractDiscriminant::from_constant(EnumDiscriminant { value: 252, ty: U8 }),
            AbstractDiscriminant {
                encoding: U8,
                value: DiscriminantValue::Unsigned(AbstractU32::from_constant(252)),
            }
        );
        assert_eq!(
            AbstractDiscriminant::from_constant(EnumDiscriminant {
                value: 65532,
                ty: I16
            }),
            AbstractDiscriminant {
                encoding: I16,
                value: DiscriminantValue::Signed(AbstractI32::from_constant(-4)),
            }
        );
        assert_eq!(
            AbstractDiscriminant::from_constant(EnumDiscriminant {
                value: 65532,
                ty: U16
            }),
            AbstractDiscriminant {
                encoding: U16,
                value: DiscriminantValue::Unsigned(AbstractU32::from_constant(65532)),
            }
        );
        assert_eq!(
            AbstractDiscriminant::from_constant(EnumDiscriminant {
                value: 0xffff_fffc,
                ty: Int::I32,
            }),
            AbstractDiscriminant {
                encoding: Int::I32,
                value: DiscriminantValue::Signed(AbstractI32::from_constant(-4)),
            }
        );
        assert_eq!(
            AbstractDiscriminant::from_constant(EnumDiscriminant {
                value: 0xffff_fffc,
                ty: Int::U32,
            }),
            AbstractDiscriminant {
                encoding: Int::U32,
                value: DiscriminantValue::Unsigned(AbstractU32::from_constant(0xffff_fffc)),
            }
        );
    }

    #[test]
    fn from_abstract_i32() {
        assert_eq!(
            AbstractDiscriminant::from_abstract_i32(
                I8,
                AbstractI32::from_intervals([-129..=-127, 126..=128]),
            ),
            AbstractDiscriminant {
                encoding: I8,
                value: DiscriminantValue::Signed(AbstractI32::from_intervals([
                    -128..=-127,
                    126..=127
                ])),
            }
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_constant(255)),
            AbstractDiscriminant::bottom(I8)
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_i32(
                I16,
                AbstractI32::from_intervals([-32769..=32768]),
            ),
            AbstractDiscriminant::top(I16)
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_i32(
                U8,
                AbstractI32::from_intervals([-1..=1, 254..=256]),
            ),
            AbstractDiscriminant {
                encoding: U8,
                value: DiscriminantValue::Unsigned(AbstractU32::from_intervals([0..=1, 254..=255])),
            }
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_i32(U8, AbstractI32::from_constant(-1)),
            AbstractDiscriminant::bottom(U8)
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_i32(
                U16,
                AbstractI32::from_intervals([65534..=65536])
            ),
            AbstractDiscriminant {
                encoding: U16,
                value: DiscriminantValue::Unsigned(AbstractU32::from_intervals([65534..=65535])),
            }
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_i32(Int::U32, AbstractI32::from_constant(-1)),
            AbstractDiscriminant {
                encoding: Int::U32,
                value: DiscriminantValue::Unsigned(AbstractU32::from_constant(u32::MAX)),
            }
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::top()),
            AbstractDiscriminant::top(I8)
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_i32(U8, AbstractI32::top()),
            AbstractDiscriminant::top(U8)
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::bottom()),
            AbstractDiscriminant::bottom(I8)
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_i32(U8, AbstractI32::bottom()),
            AbstractDiscriminant::bottom(U8)
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_i32(
                U8,
                AbstractI32::from_intervals([-1..=1, 3..=4, 6..=7, 9..=10]),
            ),
            AbstractDiscriminant::top(U8)
        );
    }

    #[test]
    fn from_abstract_u32() {
        assert_eq!(
            AbstractDiscriminant::from_abstract_u32(
                I8,
                AbstractU32::from_intervals([126..=128, 0xffff_ff7f..=0xffff_ff81]),
            ),
            AbstractDiscriminant {
                encoding: I8,
                value: DiscriminantValue::Signed(AbstractI32::from_intervals([
                    -128..=-127,
                    126..=127
                ])),
            }
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_u32(I8, AbstractU32::from_constant(255)),
            AbstractDiscriminant::bottom(I8)
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_u32(I16, AbstractU32::from_constant(u32::MAX)),
            AbstractDiscriminant {
                encoding: I16,
                value: DiscriminantValue::Signed(AbstractI32::from_constant(-1)),
            }
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_u32(Int::I32, AbstractU32::from_constant(u32::MAX)),
            AbstractDiscriminant {
                encoding: Int::I32,
                value: DiscriminantValue::Signed(AbstractI32::from_constant(-1)),
            }
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_intervals([254..=256])),
            AbstractDiscriminant {
                encoding: U8,
                value: DiscriminantValue::Unsigned(AbstractU32::from_intervals([254..=255])),
            }
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_constant(256)),
            AbstractDiscriminant::bottom(U8)
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_u32(
                U16,
                AbstractU32::from_intervals([65534..=65536])
            ),
            AbstractDiscriminant {
                encoding: U16,
                value: DiscriminantValue::Unsigned(AbstractU32::from_intervals([65534..=65535])),
            }
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_u32(I8, AbstractU32::top()),
            AbstractDiscriminant::top(I8)
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::top()),
            AbstractDiscriminant::top(U8)
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_u32(I8, AbstractU32::bottom()),
            AbstractDiscriminant::bottom(I8)
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::bottom()),
            AbstractDiscriminant::bottom(U8)
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_u32(
                I8,
                AbstractU32::from_intervals([0..=1, 3..=4, 6..=7, 0x7fff_ffff..=0x8000_0000]),
            ),
            AbstractDiscriminant::top(I8)
        );
    }

    #[test]
    fn to_singleton() {
        assert_eq!(
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_constant(-4))
                .to_singleton(),
            Some(EnumDiscriminant { value: 252, ty: I8 })
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_i32(I16, AbstractI32::from_constant(-4))
                .to_singleton(),
            Some(EnumDiscriminant {
                value: 65532,
                ty: I16
            })
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_i32(Int::I32, AbstractI32::from_constant(-4))
                .to_singleton(),
            Some(EnumDiscriminant {
                value: 0xffff_fffc,
                ty: Int::I32
            })
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_constant(252))
                .to_singleton(),
            Some(EnumDiscriminant { value: 252, ty: U8 })
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_u32(U16, AbstractU32::from_constant(65532))
                .to_singleton(),
            Some(EnumDiscriminant {
                value: 65532,
                ty: U16
            })
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_u32(Int::U32, AbstractU32::from_constant(u32::MAX))
                .to_singleton(),
            Some(EnumDiscriminant {
                value: u32::MAX as u128,
                ty: Int::U32
            })
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_intervals([-4..=-3]))
                .to_singleton(),
            None
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_intervals([3..=4]))
                .to_singleton(),
            None
        );
        assert_eq!(AbstractDiscriminant::top(I8).to_singleton(), None);
        assert_eq!(AbstractDiscriminant::top(U8).to_singleton(), None);
        assert_eq!(AbstractDiscriminant::bottom(I8).to_singleton(), None);
        assert_eq!(AbstractDiscriminant::bottom(U8).to_singleton(), None);
    }

    #[test]
    fn to_abstract_i32() {
        assert_eq!(
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_intervals([-3..=2]))
                .to_abstract_i32(),
            AbstractI32::from_intervals([-3..=2])
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_intervals([250..=255]))
                .to_abstract_i32(),
            AbstractI32::from_intervals([250..=255])
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_u32(
                Int::U32,
                AbstractU32::from_intervals([0..=1, u32::MAX..=u32::MAX]),
            )
            .to_abstract_i32(),
            AbstractI32::from_intervals([-1..=1])
        );
        assert_eq!(
            AbstractDiscriminant::top(I8).to_abstract_i32(),
            AbstractI32::from_intervals([-128..=127])
        );
        assert_eq!(
            AbstractDiscriminant::top(U8).to_abstract_i32(),
            AbstractI32::from_intervals([0..=255])
        );
        assert_eq!(
            AbstractDiscriminant::top(Int::I32).to_abstract_i32(),
            AbstractI32::top()
        );
        assert_eq!(
            AbstractDiscriminant::top(Int::U32).to_abstract_i32(),
            AbstractI32::top()
        );
        assert_eq!(
            AbstractDiscriminant::bottom(I8).to_abstract_i32(),
            AbstractI32::bottom()
        );
        assert_eq!(
            AbstractDiscriminant::bottom(U8).to_abstract_i32(),
            AbstractI32::bottom()
        );
    }

    #[test]
    fn to_abstract_u32() {
        assert_eq!(
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_intervals([-3..=2]))
                .to_abstract_u32(),
            AbstractU32::from_intervals([0..=2, 0xffff_fffd..=u32::MAX])
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_intervals([250..=255]))
                .to_abstract_u32(),
            AbstractU32::from_intervals([250..=255])
        );
        assert_eq!(
            AbstractDiscriminant::top(I8).to_abstract_u32(),
            AbstractU32::from_intervals([0..=127, 0xffff_ff80..=u32::MAX])
        );
        assert_eq!(
            AbstractDiscriminant::top(U8).to_abstract_u32(),
            AbstractU32::from_intervals([0..=255])
        );
        assert_eq!(
            AbstractDiscriminant::top(Int::I32).to_abstract_u32(),
            AbstractU32::top()
        );
        assert_eq!(
            AbstractDiscriminant::top(Int::U32).to_abstract_u32(),
            AbstractU32::top()
        );
        assert_eq!(
            AbstractDiscriminant::bottom(I8).to_abstract_u32(),
            AbstractU32::bottom()
        );
        assert_eq!(
            AbstractDiscriminant::bottom(U8).to_abstract_u32(),
            AbstractU32::bottom()
        );
    }

    #[test]
    fn is_top() {
        assert!(AbstractDiscriminant::top(I8).is_top());
        assert!(
            !AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_constant(-4)).is_top()
        );
        assert!(!AbstractDiscriminant::bottom(I8).is_top());
        assert!(AbstractDiscriminant::top(U8).is_top());
        assert!(
            !AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_constant(252)).is_top()
        );
        assert!(!AbstractDiscriminant::bottom(U8).is_top());
    }

    #[test]
    fn is_bottom() {
        assert!(AbstractDiscriminant::bottom(I8).is_bottom());
        assert!(
            !AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_constant(0)).is_bottom()
        );
        assert!(!AbstractDiscriminant::top(I8).is_bottom());
        assert!(AbstractDiscriminant::bottom(U8).is_bottom());
        assert!(
            !AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_constant(0)).is_bottom()
        );
        assert!(!AbstractDiscriminant::top(U8).is_bottom());
    }

    #[test]
    fn contains() {
        let signed = AbstractDiscriminant::from_abstract_i32(
            I8,
            AbstractI32::from_intervals([-10..=-8, 1..=3]),
        );

        assert!(signed.contains(EnumDiscriminant { value: 247, ty: I8 }));
        assert!(signed.contains(EnumDiscriminant { value: 3, ty: I8 }));
        assert!(!signed.contains(EnumDiscriminant { value: 0, ty: I8 }));
        assert!(AbstractDiscriminant::top(I8).contains(EnumDiscriminant { value: 0, ty: I8 }));
        assert!(!AbstractDiscriminant::bottom(I8).contains(EnumDiscriminant { value: 0, ty: I8 }));
        assert!(!signed.contains(EnumDiscriminant { value: 3, ty: U8 }));
        assert!(!signed.contains(EnumDiscriminant { value: 3, ty: I16 }));

        let unsigned = AbstractDiscriminant::from_abstract_u32(
            U8,
            AbstractU32::from_intervals([1..=3, 248..=250]),
        );

        assert!(unsigned.contains(EnumDiscriminant { value: 2, ty: U8 }));
        assert!(unsigned.contains(EnumDiscriminant { value: 250, ty: U8 }));
        assert!(!unsigned.contains(EnumDiscriminant { value: 4, ty: U8 }));
        assert!(AbstractDiscriminant::top(U8).contains(EnumDiscriminant { value: 0, ty: U8 }));
        assert!(!AbstractDiscriminant::bottom(U8).contains(EnumDiscriminant { value: 0, ty: U8 }));
        assert!(!unsigned.contains(EnumDiscriminant { value: 2, ty: I8 }));
        assert!(!unsigned.contains(EnumDiscriminant { value: 2, ty: U16 }));
    }

    #[test]
    fn join() {
        let left_signed = AbstractDiscriminant::from_abstract_i32(
            I8,
            AbstractI32::from_intervals([-5..=-2, 3..=4]),
        );
        let right_signed =
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_intervals([-1..=2]));

        assert_eq!(
            left_signed.join(&right_signed),
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_intervals([-5..=4]))
        );
        assert_eq!(
            left_signed.join(&AbstractDiscriminant::bottom(I8)),
            left_signed
        );
        assert_eq!(
            AbstractDiscriminant::bottom(I8).join(&left_signed),
            left_signed
        );
        assert_eq!(
            left_signed.join(&AbstractDiscriminant::top(I8)),
            AbstractDiscriminant::top(I8)
        );
        assert_eq!(
            AbstractDiscriminant::top(I8).join(&left_signed),
            AbstractDiscriminant::top(I8)
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_i32(
                I8,
                AbstractI32::from_intervals([-8..=-8, -6..=-6, -4..=-4, -2..=-2])
            )
            .join(&AbstractDiscriminant::from_abstract_i32(
                I8,
                AbstractI32::from_constant(0)
            )),
            AbstractDiscriminant::top(I8)
        );

        let left_unsigned = AbstractDiscriminant::from_abstract_u32(
            U8,
            AbstractU32::from_intervals([0..=2, 8..=9]),
        );
        let right_unsigned =
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_intervals([3..=7]));

        assert_eq!(
            left_unsigned.join(&right_unsigned),
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_intervals([0..=9]))
        );
        assert_eq!(
            left_unsigned.join(&AbstractDiscriminant::bottom(U8)),
            left_unsigned
        );
        assert_eq!(
            AbstractDiscriminant::bottom(U8).join(&left_unsigned),
            left_unsigned
        );
        assert_eq!(
            left_unsigned.join(&AbstractDiscriminant::top(U8)),
            AbstractDiscriminant::top(U8)
        );
        assert_eq!(
            AbstractDiscriminant::top(U8).join(&left_unsigned),
            AbstractDiscriminant::top(U8)
        );
        assert_eq!(
            AbstractDiscriminant::from_abstract_u32(
                U8,
                AbstractU32::from_intervals([0..=0, 2..=2, 4..=4, 6..=6])
            )
            .join(&AbstractDiscriminant::from_abstract_u32(
                U8,
                AbstractU32::from_constant(8)
            )),
            AbstractDiscriminant::top(U8)
        );
    }

    #[test]
    fn refine() {
        let left_signed = AbstractDiscriminant::from_abstract_i32(
            I8,
            AbstractI32::from_intervals([-10..=-5, 0..=10]),
        );
        let right_signed =
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_intervals([-7..=3]));

        assert_eq!(
            left_signed.refine(&right_signed),
            AbstractDiscriminant::from_abstract_i32(
                I8,
                AbstractI32::from_intervals([-7..=-5, 0..=3])
            )
        );
        assert_eq!(
            left_signed.refine(&AbstractDiscriminant::top(I8)),
            left_signed
        );
        assert_eq!(
            AbstractDiscriminant::top(I8).refine(&left_signed),
            left_signed
        );
        assert_eq!(
            left_signed.refine(&AbstractDiscriminant::bottom(I8)),
            AbstractDiscriminant::bottom(I8)
        );
        assert_eq!(
            AbstractDiscriminant::bottom(I8).refine(&left_signed),
            AbstractDiscriminant::bottom(I8)
        );
        assert_eq!(
            left_signed.refine(&AbstractDiscriminant::from_abstract_i32(
                I8,
                AbstractI32::from_constant(-1)
            )),
            AbstractDiscriminant::bottom(I8)
        );

        let left_unsigned = AbstractDiscriminant::from_abstract_u32(
            U8,
            AbstractU32::from_intervals([0..=5, 10..=15]),
        );
        let right_unsigned =
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_intervals([3..=12]));

        assert_eq!(
            left_unsigned.refine(&right_unsigned),
            AbstractDiscriminant::from_abstract_u32(
                U8,
                AbstractU32::from_intervals([3..=5, 10..=12])
            )
        );
        assert_eq!(
            left_unsigned.refine(&AbstractDiscriminant::top(U8)),
            left_unsigned
        );
        assert_eq!(
            AbstractDiscriminant::top(U8).refine(&left_unsigned),
            left_unsigned
        );
        assert_eq!(
            left_unsigned.refine(&AbstractDiscriminant::bottom(U8)),
            AbstractDiscriminant::bottom(U8)
        );
        assert_eq!(
            AbstractDiscriminant::bottom(U8).refine(&left_unsigned),
            AbstractDiscriminant::bottom(U8)
        );
        assert_eq!(
            left_unsigned.refine(&AbstractDiscriminant::from_abstract_u32(
                U8,
                AbstractU32::from_constant(6)
            )),
            AbstractDiscriminant::bottom(U8)
        );

        let left_many_intervals_signed = AbstractDiscriminant::from_abstract_i32(
            I8,
            AbstractI32::from_intervals([0..=10, 20..=30, 40..=50, 60..=70]),
        );
        let right_many_intervals_signed = AbstractDiscriminant::from_abstract_i32(
            I8,
            AbstractI32::from_intervals([5..=22, 25..=42, 45..=62, 65..=75]),
        );

        assert_eq!(
            left_many_intervals_signed.refine(&right_many_intervals_signed),
            left_many_intervals_signed
        );

        let left_many_intervals_unsigned = AbstractDiscriminant::from_abstract_u32(
            U8,
            AbstractU32::from_intervals([0..=10, 20..=30, 40..=50, 60..=70]),
        );
        let right_many_intervals_unsigned = AbstractDiscriminant::from_abstract_u32(
            U8,
            AbstractU32::from_intervals([5..=22, 25..=42, 45..=62, 65..=75]),
        );

        assert_eq!(
            left_many_intervals_unsigned.refine(&right_many_intervals_unsigned),
            left_many_intervals_unsigned
        );
    }

    #[test]
    fn is_disjoint() {
        let signed =
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_intervals([-3..=-1]));

        assert!(signed.is_disjoint(&AbstractDiscriminant::from_abstract_i32(
            I8,
            AbstractI32::from_constant(0)
        )));
        assert!(
            !signed.is_disjoint(&AbstractDiscriminant::from_abstract_i32(
                I8,
                AbstractI32::from_constant(-1)
            ))
        );
        assert!(!AbstractDiscriminant::top(I8).is_disjoint(&signed));
        assert!(AbstractDiscriminant::bottom(I8).is_disjoint(&AbstractDiscriminant::top(I8)));

        let unsigned =
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_intervals([1..=3]));

        assert!(
            unsigned.is_disjoint(&AbstractDiscriminant::from_abstract_u32(
                U8,
                AbstractU32::from_constant(4)
            ))
        );
        assert!(
            !unsigned.is_disjoint(&AbstractDiscriminant::from_abstract_u32(
                U8,
                AbstractU32::from_constant(3)
            ))
        );
        assert!(!AbstractDiscriminant::top(U8).is_disjoint(&unsigned));
        assert!(AbstractDiscriminant::bottom(U8).is_disjoint(&AbstractDiscriminant::top(U8)));
    }

    #[test]
    fn is_subset() {
        let signed = AbstractDiscriminant::from_abstract_i32(
            I8,
            AbstractI32::from_intervals([-3..=-1, 2..=4]),
        );
        let signed_superset =
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_intervals([-5..=5]));

        assert!(AbstractDiscriminant::bottom(I8).is_subset(&AbstractDiscriminant::bottom(I8)));
        assert!(AbstractDiscriminant::bottom(I8).is_subset(&signed));
        assert!(signed.is_subset(&signed));
        assert!(signed.is_subset(&signed_superset));
        assert!(!signed_superset.is_subset(&signed));
        assert!(signed.is_subset(&AbstractDiscriminant::top(I8)));
        assert!(!AbstractDiscriminant::top(I8).is_subset(&signed));

        let unsigned = AbstractDiscriminant::from_abstract_u32(
            U8,
            AbstractU32::from_intervals([1..=3, 8..=9]),
        );
        let unsigned_superset =
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_intervals([0..=10]));

        assert!(AbstractDiscriminant::bottom(U8).is_subset(&AbstractDiscriminant::bottom(U8)));
        assert!(AbstractDiscriminant::bottom(U8).is_subset(&unsigned));
        assert!(unsigned.is_subset(&unsigned));
        assert!(unsigned.is_subset(&unsigned_superset));
        assert!(!unsigned_superset.is_subset(&unsigned));
        assert!(unsigned.is_subset(&AbstractDiscriminant::top(U8)));
        assert!(!AbstractDiscriminant::top(U8).is_subset(&unsigned));
    }

    #[test]
    fn abstract_eq() {
        let signed_constant =
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_constant(-1));
        let signed =
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_intervals([-3..=-1]));

        assert_eq!(
            signed_constant.abstract_eq(&signed_constant),
            AbstractBool::Const(true)
        );
        assert_eq!(
            signed.abstract_eq(&AbstractDiscriminant::from_abstract_i32(
                I8,
                AbstractI32::from_intervals([1..=3])
            )),
            AbstractBool::Const(false)
        );
        assert_eq!(signed.abstract_eq(&signed_constant), AbstractBool::Top);
        assert_eq!(
            AbstractDiscriminant::top(I8).abstract_eq(&AbstractDiscriminant::top(I8)),
            AbstractBool::Top
        );
        assert_eq!(
            AbstractDiscriminant::bottom(I8).abstract_eq(&signed),
            AbstractBool::Bottom
        );
        assert_eq!(
            signed.abstract_eq(&AbstractDiscriminant::bottom(I8)),
            AbstractBool::Bottom
        );

        let unsigned_constant =
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_constant(255));
        let unsigned =
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_intervals([253..=255]));

        assert_eq!(
            unsigned_constant.abstract_eq(&unsigned_constant),
            AbstractBool::Const(true)
        );
        assert_eq!(
            unsigned.abstract_eq(&AbstractDiscriminant::from_abstract_u32(
                U8,
                AbstractU32::from_intervals([1..=3])
            )),
            AbstractBool::Const(false)
        );
        assert_eq!(unsigned.abstract_eq(&unsigned_constant), AbstractBool::Top);
        assert_eq!(
            AbstractDiscriminant::top(U8).abstract_eq(&AbstractDiscriminant::top(U8)),
            AbstractBool::Top
        );
        assert_eq!(
            AbstractDiscriminant::bottom(U8).abstract_eq(&unsigned),
            AbstractBool::Bottom
        );
        assert_eq!(
            unsigned.abstract_eq(&AbstractDiscriminant::bottom(U8)),
            AbstractBool::Bottom
        );
    }

    #[test]
    fn abstract_eq_inv() {
        let left_signed =
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_intervals([-3..=3]));
        let right_signed =
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_intervals([1..=5]));
        let intersection_signed =
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_intervals([1..=3]));
        let zero_signed =
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_constant(0));

        assert_eq!(
            left_signed.abstract_eq_inv(&right_signed, &AbstractBool::Const(true)),
            (intersection_signed.clone(), intersection_signed)
        );
        assert_eq!(
            left_signed.abstract_eq_inv(&zero_signed, &AbstractBool::Const(false)),
            (
                AbstractDiscriminant::from_abstract_i32(
                    I8,
                    AbstractI32::from_intervals([-3..=-1, 1..=3])
                ),
                zero_signed.clone()
            )
        );
        assert_eq!(
            left_signed.abstract_eq_inv(&right_signed, &AbstractBool::Const(false)),
            (left_signed.clone(), right_signed.clone())
        );
        assert_eq!(
            left_signed.abstract_eq_inv(&right_signed, &AbstractBool::Top),
            (left_signed.clone(), right_signed.clone())
        );
        assert_eq!(
            left_signed.abstract_eq_inv(&right_signed, &AbstractBool::Bottom),
            (
                AbstractDiscriminant::bottom(I8),
                AbstractDiscriminant::bottom(I8)
            )
        );
        assert_eq!(
            zero_signed.abstract_eq_inv(&zero_signed, &AbstractBool::Const(false)),
            (
                AbstractDiscriminant::bottom(I8),
                AbstractDiscriminant::bottom(I8)
            )
        );
        assert_eq!(
            zero_signed.abstract_eq_inv(&right_signed, &AbstractBool::Const(true)),
            (
                AbstractDiscriminant::bottom(I8),
                AbstractDiscriminant::bottom(I8)
            )
        );
        assert_eq!(
            AbstractDiscriminant::bottom(I8).abstract_eq_inv(&left_signed, &AbstractBool::Top),
            (
                AbstractDiscriminant::bottom(I8),
                AbstractDiscriminant::bottom(I8)
            )
        );

        let minus_one = AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_constant(-1));

        assert_eq!(
            AbstractDiscriminant::top(I8).abstract_eq_inv(&minus_one, &AbstractBool::Const(false)),
            (
                AbstractDiscriminant::from_abstract_i32(
                    I8,
                    AbstractI32::from_intervals([-128..=-2, 0..=127])
                ),
                minus_one
            )
        );

        let left_unsigned =
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_intervals([0..=3]));
        let right_unsigned =
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_intervals([1..=5]));
        let intersection_unsigned =
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_intervals([1..=3]));
        let zero_unsigned =
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_constant(0));

        assert_eq!(
            left_unsigned.abstract_eq_inv(&right_unsigned, &AbstractBool::Const(true)),
            (intersection_unsigned.clone(), intersection_unsigned)
        );
        assert_eq!(
            left_unsigned.abstract_eq_inv(&zero_unsigned, &AbstractBool::Const(false)),
            (
                AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_intervals([1..=3])),
                zero_unsigned.clone()
            )
        );
        assert_eq!(
            left_unsigned.abstract_eq_inv(&right_unsigned, &AbstractBool::Const(false)),
            (left_unsigned.clone(), right_unsigned.clone())
        );
        assert_eq!(
            left_unsigned.abstract_eq_inv(&right_unsigned, &AbstractBool::Top),
            (left_unsigned.clone(), right_unsigned.clone())
        );
        assert_eq!(
            left_unsigned.abstract_eq_inv(&right_unsigned, &AbstractBool::Bottom),
            (
                AbstractDiscriminant::bottom(U8),
                AbstractDiscriminant::bottom(U8)
            )
        );
        assert_eq!(
            zero_unsigned.abstract_eq_inv(&zero_unsigned, &AbstractBool::Const(false)),
            (
                AbstractDiscriminant::bottom(U8),
                AbstractDiscriminant::bottom(U8)
            )
        );
        assert_eq!(
            zero_unsigned.abstract_eq_inv(&right_unsigned, &AbstractBool::Const(true)),
            (
                AbstractDiscriminant::bottom(U8),
                AbstractDiscriminant::bottom(U8)
            )
        );
        assert_eq!(
            AbstractDiscriminant::bottom(U8).abstract_eq_inv(&left_unsigned, &AbstractBool::Top),
            (
                AbstractDiscriminant::bottom(U8),
                AbstractDiscriminant::bottom(U8)
            )
        );

        let max = AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_constant(255));

        assert_eq!(
            AbstractDiscriminant::top(U8).abstract_eq_inv(&max, &AbstractBool::Const(false)),
            (
                AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_intervals([0..=254])),
                max
            )
        );

        let left_many_intervals_signed = AbstractDiscriminant::from_abstract_i32(
            I8,
            AbstractI32::from_intervals([0..=10, 20..=20, 40..=40, 60..=60]),
        );
        let zero_many_intervals_signed =
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_constant(0));
        let one_signed = AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_constant(1));

        assert_eq!(
            left_many_intervals_signed
                .abstract_eq_inv(&zero_many_intervals_signed, &AbstractBool::Const(false)),
            (
                AbstractDiscriminant::from_abstract_i32(
                    I8,
                    AbstractI32::from_intervals([1..=10, 20..=20, 40..=40, 60..=60])
                ),
                zero_many_intervals_signed
            )
        );
        assert_eq!(
            left_many_intervals_signed.abstract_eq_inv(&one_signed, &AbstractBool::Const(false)),
            (left_many_intervals_signed.clone(), one_signed)
        );

        let left_many_intervals_unsigned = AbstractDiscriminant::from_abstract_u32(
            U8,
            AbstractU32::from_intervals([0..=10, 20..=20, 40..=40, 60..=60]),
        );
        let zero_many_intervals_unsigned =
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_constant(0));
        let one_unsigned =
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_constant(1));

        assert_eq!(
            left_many_intervals_unsigned
                .abstract_eq_inv(&zero_many_intervals_unsigned, &AbstractBool::Const(false)),
            (
                AbstractDiscriminant::from_abstract_u32(
                    U8,
                    AbstractU32::from_intervals([1..=10, 20..=20, 40..=40, 60..=60])
                ),
                zero_many_intervals_unsigned
            )
        );
        assert_eq!(
            left_many_intervals_unsigned
                .abstract_eq_inv(&one_unsigned, &AbstractBool::Const(false)),
            (left_many_intervals_unsigned.clone(), one_unsigned)
        );
    }

    #[test]
    fn abstract_not_eq() {
        let signed_constant =
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_constant(-1));
        let signed =
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_intervals([-3..=-1]));

        assert_eq!(
            signed_constant.abstract_not_eq(&signed_constant),
            AbstractBool::Const(false)
        );
        assert_eq!(
            signed.abstract_not_eq(&AbstractDiscriminant::from_abstract_i32(
                I8,
                AbstractI32::from_intervals([1..=3])
            )),
            AbstractBool::Const(true)
        );
        assert_eq!(signed.abstract_not_eq(&signed_constant), AbstractBool::Top);
        assert_eq!(
            AbstractDiscriminant::bottom(I8).abstract_not_eq(&signed),
            AbstractBool::Bottom
        );
        assert_eq!(
            signed.abstract_not_eq(&AbstractDiscriminant::bottom(I8)),
            AbstractBool::Bottom
        );

        let unsigned_constant =
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_constant(255));
        let unsigned =
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_intervals([253..=255]));

        assert_eq!(
            unsigned_constant.abstract_not_eq(&unsigned_constant),
            AbstractBool::Const(false)
        );
        assert_eq!(
            unsigned.abstract_not_eq(&AbstractDiscriminant::from_abstract_u32(
                U8,
                AbstractU32::from_intervals([1..=3])
            )),
            AbstractBool::Const(true)
        );
        assert_eq!(
            unsigned.abstract_not_eq(&unsigned_constant),
            AbstractBool::Top
        );
        assert_eq!(
            AbstractDiscriminant::bottom(U8).abstract_not_eq(&unsigned),
            AbstractBool::Bottom
        );
        assert_eq!(
            unsigned.abstract_not_eq(&AbstractDiscriminant::bottom(U8)),
            AbstractBool::Bottom
        );
    }

    #[test]
    fn abstract_not_eq_inv() {
        let left_signed =
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_intervals([-1..=1]));
        let zero_signed =
            AbstractDiscriminant::from_abstract_i32(I8, AbstractI32::from_constant(0));

        assert_eq!(
            left_signed.abstract_not_eq_inv(&zero_signed, &AbstractBool::Const(true)),
            (
                AbstractDiscriminant::from_abstract_i32(
                    I8,
                    AbstractI32::from_intervals([-1..=-1, 1..=1])
                ),
                zero_signed.clone()
            )
        );
        assert_eq!(
            left_signed.abstract_not_eq_inv(&zero_signed, &AbstractBool::Const(false)),
            (zero_signed.clone(), zero_signed.clone())
        );
        assert_eq!(
            left_signed.abstract_not_eq_inv(&zero_signed, &AbstractBool::Top),
            (left_signed.clone(), zero_signed.clone())
        );
        assert_eq!(
            left_signed.abstract_not_eq_inv(&zero_signed, &AbstractBool::Bottom),
            (
                AbstractDiscriminant::bottom(I8),
                AbstractDiscriminant::bottom(I8)
            )
        );
        assert_eq!(
            zero_signed.abstract_not_eq_inv(&zero_signed, &AbstractBool::Const(true)),
            (
                AbstractDiscriminant::bottom(I8),
                AbstractDiscriminant::bottom(I8)
            )
        );

        let left_unsigned =
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_intervals([0..=2]));
        let zero_unsigned =
            AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_constant(0));

        assert_eq!(
            left_unsigned.abstract_not_eq_inv(&zero_unsigned, &AbstractBool::Const(true)),
            (
                AbstractDiscriminant::from_abstract_u32(U8, AbstractU32::from_intervals([1..=2])),
                zero_unsigned.clone()
            )
        );
        assert_eq!(
            left_unsigned.abstract_not_eq_inv(&zero_unsigned, &AbstractBool::Const(false)),
            (zero_unsigned.clone(), zero_unsigned.clone())
        );
        assert_eq!(
            left_unsigned.abstract_not_eq_inv(&zero_unsigned, &AbstractBool::Top),
            (left_unsigned.clone(), zero_unsigned.clone())
        );
        assert_eq!(
            left_unsigned.abstract_not_eq_inv(&zero_unsigned, &AbstractBool::Bottom),
            (
                AbstractDiscriminant::bottom(U8),
                AbstractDiscriminant::bottom(U8)
            )
        );
        assert_eq!(
            zero_unsigned.abstract_not_eq_inv(&zero_unsigned, &AbstractBool::Const(true)),
            (
                AbstractDiscriminant::bottom(U8),
                AbstractDiscriminant::bottom(U8)
            )
        );
    }
}
