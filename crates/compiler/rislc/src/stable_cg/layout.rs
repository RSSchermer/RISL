use std::assert_matches::assert_matches;
use std::mem;

use rustc_middle::bug;
use rustc_public::abi::{
    FieldsShape, IntegerLength, LayoutShape, Primitive, Scalar, ValueAbi, VariantsShape,
    WrappingRange,
};
use rustc_public::target::{MachineInfo, MachineSize};
use rustc_public::ty::{Region, RegionKind, RigidTy, Ty, TyKind, UintTy, VariantIdx};
use rustc_public_bridge::IndexedVal;
use smallvec::SmallVec;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TyAndLayout {
    pub ty: Ty,
    pub layout: LayoutShape,
}

impl TyAndLayout {
    pub fn is_zst(&self) -> bool {
        self.layout.is_sized() && self.layout.size.bits() == 0
    }

    pub fn is_scalar_enum(&self) -> bool {
        matches!(self.layout.abi, ValueAbi::Scalar(_))
            && matches!(self.ty.kind(), TyKind::RigidTy(RigidTy::Adt(def, _))
                if def.kind().is_enum()
                    && def.variants_iter().all(|variant| variant.fields().is_empty()))
    }

    pub fn requires_variant_representation(&self) -> bool {
        matches!(self.layout.variants, VariantsShape::Multiple { .. }) && !self.is_scalar_enum()
    }

    pub fn scalar_enum_discriminant(&self, variant: VariantIdx) -> u128 {
        assert!(self.is_scalar_enum());

        let TyKind::RigidTy(RigidTy::Adt(def, _)) = self.ty.kind() else {
            unreachable!();
        };
        let ValueAbi::Scalar(scalar) = self.layout.abi else {
            unreachable!();
        };

        scalar.sign_extend(def.discriminant_for_variant(variant).val)
    }

    pub fn scalar_is_bool(&self, scalar: Scalar) -> bool {
        // Keep fieldless enum tags as integers, even when their valid range is just 0..=1.
        matches!(
            scalar,
            Scalar::Initialized {
                value: Primitive::Int {
                    length: IntegerLength::I8,
                    signed: false
                },
                valid_range: WrappingRange { start: 0, end: 1 },
            }
        ) && !self
            .clone()
            .unpack_immediate_or_scalar_pair()
            .is_scalar_enum()
    }

    pub fn expect_from_ty(ty: Ty) -> Self {
        let layout = ty
            .layout()
            .expect("type should have valid layout during codegen");

        TyAndLayout {
            ty,
            layout: layout.shape(),
        }
    }

    pub fn field(&self, i: usize) -> TyAndLayout {
        enum TyMaybeWithLayout {
            Ty(Ty),
            TyAndLayout(TyAndLayout),
        }

        fn field_ty_or_layout(this: &TyAndLayout, i: usize) -> TyMaybeWithLayout {
            let TyKind::RigidTy(ty) = this.ty.kind() else {
                bug!("only rigid types can project to fields")
            };

            match ty {
                // Types that don't have fields.
                RigidTy::Bool
                | RigidTy::Char
                | RigidTy::Int(..)
                | RigidTy::Uint(..)
                | RigidTy::Float(..)
                | RigidTy::FnPtr(..)
                | RigidTy::Never
                | RigidTy::FnDef(..)
                | RigidTy::CoroutineWitness(..)
                | RigidTy::Foreign(..)
                | RigidTy::Pat(..)
                | RigidTy::Dynamic(..) => {
                    bug!("TyAndLayout::field({:?}): not applicable", this)
                }

                // Types that are not supported by RISL.
                RigidTy::Coroutine(..) | RigidTy::CoroutineClosure(..) => {
                    bug!("Type field projection not supported by RISL for {:?}", ty)
                }

                // Potentially-wide pointers.
                RigidTy::Ref(_, pointee, mutability) | RigidTy::RawPtr(pointee, mutability) => {
                    assert!(i < this.layout.fields.count());

                    if i == 0 {
                        let unit_ty = Ty::new_tuple(&[]);

                        let unit_ptr_ty = if matches!(ty, RigidTy::RawPtr(..)) {
                            Ty::new_ptr(unit_ty, mutability)
                        } else {
                            Ty::new_ref(
                                Region {
                                    kind: RegionKind::ReStatic,
                                },
                                unit_ty,
                                mutability,
                            )
                        };
                        let layout = unit_ptr_ty.layout().unwrap().shape();

                        TyMaybeWithLayout::TyAndLayout(TyAndLayout {
                            ty: this.ty,
                            layout,
                        })
                    } else if i == 1 {
                        // We assume the second field is the size slice, as other wide pointer types
                        // are not supported by RISL, and should have triggered errors earlier.
                        let ty = Ty::usize_ty();

                        TyMaybeWithLayout::TyAndLayout(TyAndLayout::expect_from_ty(ty))
                    } else {
                        bug!()
                    }
                }

                // Arrays and slices.
                RigidTy::Array(element, _) | RigidTy::Slice(element) => {
                    TyMaybeWithLayout::Ty(element)
                }
                RigidTy::Str => {
                    TyMaybeWithLayout::Ty(Ty::from_rigid_kind(RigidTy::Uint(UintTy::U8)))
                }

                // Closures.
                RigidTy::Closure(_, args) => {
                    // The last closure argument should be a tuple type representing its up-vars
                    let Some(tupled_upvars_ty) = args.0.last().and_then(|arg| arg.ty()) else {
                        bug!(
                            "Closure args ({:?}) should declare a tuple type for its up-vars",
                            args
                        )
                    };

                    field_ty_or_layout(
                        &TyAndLayout {
                            ty: *tupled_upvars_ty,
                            layout: this.layout.clone(),
                        },
                        i,
                    )
                }

                // Tuples.
                RigidTy::Tuple(tys) => TyMaybeWithLayout::Ty(tys[i]),

                // ADTs.
                RigidTy::Adt(def, args) => {
                    match this.layout.variants {
                        VariantsShape::Single { index } => {
                            let field = &def.variant(index).unwrap().fields()[i];

                            TyMaybeWithLayout::Ty(field.ty_with_args(&args))
                        }
                        VariantsShape::Empty => bug!("there is no field in Variants::Empty types"),

                        // Discriminant field for enums (where applicable).
                        VariantsShape::Multiple { tag, tag_field, .. } => {
                            assert_eq!(i, 0, "enum only has a discriminant field");

                            TyMaybeWithLayout::Ty(tag_ty(*tag.primitive()))
                        }
                    }
                }
            }
        }

        match field_ty_or_layout(self, i) {
            TyMaybeWithLayout::Ty(field_ty) => {
                let Ok(layout) = field_ty.layout() else {
                    bug!(
                        "failed to get layout for `{field_ty}`,\n\
                         despite it being a field (#{i}) of an existing layout: {self:#?}",
                    )
                };

                TyAndLayout {
                    ty: field_ty,
                    layout: layout.shape(),
                }
            }
            TyMaybeWithLayout::TyAndLayout(field_layout) => field_layout,
        }
    }

    pub fn for_variant(self, variant_idx: VariantIdx) -> Self {
        match self.layout.variants {
            VariantsShape::Single { index } if index == variant_idx => self,
            VariantsShape::Multiple { variants, .. } => {
                let variant_shape = &variants[variant_idx.to_index()];

                TyAndLayout {
                    ty: self.ty,
                    layout: variant_shape.clone().into(),
                }
            }
            _ => bug!("invalid variant"),
        }
    }

    pub fn for_pair_parts(&self) -> (Self, Self) {
        assert_matches!(self.layout.abi, ValueAbi::ScalarPair(..));

        let memory_indices = self.layout.fields.fields_by_offset_order();
        let non_zst_indices: SmallVec<[usize; 2]> = memory_indices
            .iter()
            .copied()
            .filter(|&i| self.field(i).layout.size.bytes() != 0)
            .collect();

        assert_eq!(
            non_zst_indices.len(),
            2,
            "scalar-pair must have exactly 2 non-ZST fields"
        );

        let part_0 = self.field(non_zst_indices[0]);
        let part_1 = self.field(non_zst_indices[1]);

        (part_0, part_1)
    }

    /// If the type is a single-field aggregate wrapping a scalar or scalar-pair value, unpacks the
    /// layout to the underlying scalar or scalar-pair value.
    pub fn unpack_immediate_or_scalar_pair(mut self) -> TyAndLayout {
        while matches!(
            self.layout.abi,
            ValueAbi::Scalar(_) | ValueAbi::ScalarPair(..)
        ) && matches!(
            self.ty.kind(),
            TyKind::RigidTy(RigidTy::Adt(..) | RigidTy::Closure(..) | RigidTy::Tuple(..))
        ) && matches!(self.layout.variants, VariantsShape::Single { .. })
        {
            let mut non_zst_fields: SmallVec<[Self; 2]> = (0..self.layout.fields.count())
                .map(|i| self.field(i))
                .filter(|field| field.layout.size.bytes() != 0)
                .collect();

            if non_zst_fields.len() != 1 {
                break;
            }

            self = non_zst_fields.pop().unwrap();
        }

        self
    }
}

fn tag_ty(primitive: Primitive) -> Ty {
    let Primitive::Int {
        length,
        signed: false,
    } = primitive
    else {
        bug!(
            "expected enum tag to be an unsigned integer, got {:?}",
            primitive
        )
    };

    let uint_ty = match length {
        IntegerLength::I8 => UintTy::U8,
        IntegerLength::I16 => UintTy::U16,
        IntegerLength::I32 => UintTy::U32,
        IntegerLength::I64 => UintTy::U64,
        IntegerLength::I128 => UintTy::U128,
    };

    Ty::unsigned_ty(uint_ty)
}

pub trait ScalarExt {
    fn primitive(&self) -> &Primitive;

    fn size(&self, target: &MachineInfo) -> MachineSize;

    fn sign_extend(&self, bits: u128) -> u128 {
        if let Primitive::Int {
            length,
            signed: true,
        } = self.primitive()
        {
            let shift = 128 - length.bits();

            ((bits << shift) as i128 >> shift) as u128
        } else {
            bits
        }
    }
}

impl ScalarExt for Scalar {
    fn primitive(&self) -> &Primitive {
        match self {
            Scalar::Initialized { value, .. } => value,
            Scalar::Union { value } => value,
        }
    }

    fn size(&self, target: &MachineInfo) -> MachineSize {
        self.primitive().size(target)
    }
}
