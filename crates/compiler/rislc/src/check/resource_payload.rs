use rustc_hash::FxHashMap;
use rustc_hir::{GenericArg, QPath, TyKind};
use rustc_middle::ty::{self, Ty, TypingEnv};
use rustc_span::Span;
use rustc_span::def_id::{DefId, LocalDefId};

use crate::context::RislContext;

pub fn check_uniform(cx: &RislContext<'_>, def_id: LocalDefId) {
    check_payload(cx, def_id, PayloadKind::Uniform);
}

pub fn check_storage(cx: &RislContext<'_>, def_id: LocalDefId) {
    check_payload(cx, def_id, PayloadKind::Storage);
}

pub fn check_storage_mut(cx: &RislContext<'_>, def_id: LocalDefId) {
    check_payload(cx, def_id, PayloadKind::StorageMut);
}

#[derive(Clone, Copy)]
enum PayloadKind {
    Uniform,
    Storage,
    StorageMut,
}

impl PayloadKind {
    fn name(self) -> &'static str {
        match self {
            Self::Uniform => "Uniform",
            Self::Storage => "Storage",
            Self::StorageMut => "StorageMut",
        }
    }
}

fn check_payload(cx: &RislContext<'_>, def_id: LocalDefId, kind: PayloadKind) {
    let tcx = cx.tcx();
    let ty = tcx.normalize_erasing_regions(
        TypingEnv::fully_monomorphized(),
        tcx.type_of(def_id).instantiate_identity(),
    );

    let ty::Adt(_, args) = ty.kind() else {
        return;
    };

    let mut validator = PayloadValidator {
        cx,
        kind,
        checked: FxHashMap::default(),
    };

    if let Err(incompatible) = validator.check_ty(args.type_at(0)) {
        let name = kind.name();
        let mut diagnostic = tcx.dcx().struct_span_err(
            payload_span(cx, def_id),
            format!("the payload type of a `{name}` resource must be {name}-compatible"),
        );
        diagnostic.note(format!("`{}` is not {name}-compatible", incompatible.ty));

        if let Some(field) = incompatible.field {
            diagnostic.span_label(
                tcx.def_span(field),
                format!("field `{}` has an incompatible type", tcx.item_name(field)),
            );
        }

        if incompatible.missing_gpu {
            diagnostic.note(
                "struct payload types must be marked with `#[gpu]` or defined inside a shader \
                module",
            );
        }

        diagnostic.emit();
    }
}

fn payload_span(cx: &RislContext<'_>, def_id: LocalDefId) -> Span {
    let (_, _, ty, _) = cx.tcx().hir_expect_item(def_id).expect_static();

    if let TyKind::Path(QPath::Resolved(_, path)) = ty.kind
        && let Some(segment) = path.segments.last()
        && let Some(args) = segment.args
        && let Some(GenericArg::Type(payload)) = args.args.first()
    {
        payload.span
    } else {
        ty.span
    }
}

#[derive(Clone, Copy)]
struct IncompatibleType<'tcx> {
    ty: Ty<'tcx>,
    field: Option<DefId>,
    missing_gpu: bool,
}

struct PayloadValidator<'cx, 'tcx> {
    cx: &'cx RislContext<'tcx>,
    kind: PayloadKind,
    checked: FxHashMap<Ty<'tcx>, Result<(), IncompatibleType<'tcx>>>,
}

impl<'tcx> PayloadValidator<'_, 'tcx> {
    fn check_ty(&mut self, ty: Ty<'tcx>) -> Result<(), IncompatibleType<'tcx>> {
        let tcx = self.cx.tcx();

        if let Some(result) = self.checked.get(&ty) {
            return *result;
        }

        let result = match ty.kind() {
            ty::Uint(ty::UintTy::U32) | ty::Int(ty::IntTy::I32) | ty::Float(ty::FloatTy::F32) => {
                Ok(())
            }
            ty::Array(element, _) => self.check_ty(element),
            ty::Adt(def, args) if def.is_struct() && self.cx.is_gpu_ty_decl(def.did()) => {
                // Note that this also includes the `risl::vector` and `risl::matrix` types, as
                // those are defined as structs with #[gpu] attributes, and only have i32, u32, and
                // f32 leaves.

                let mut result = Ok(());

                for field in &def.non_enum_variant().fields {
                    let field_ty = tcx.normalize_erasing_regions(
                        TypingEnv::fully_monomorphized(),
                        field.ty(tcx, args),
                    );

                    if let Err(mut incompatible) = self.check_ty(field_ty) {
                        incompatible.field.get_or_insert(field.did);
                        result = Err(incompatible);

                        break;
                    }
                }

                result
            }
            ty::Slice(element)
                if matches!(self.kind, PayloadKind::Storage | PayloadKind::StorageMut) =>
            {
                self.check_ty(element)
            }
            _ => Err(IncompatibleType {
                ty,
                field: None,
                missing_gpu: matches!(ty.kind(), ty::Adt(def, _) if def.is_struct()),
            }),
        };

        self.checked.insert(ty, result);

        result
    }
}
