use rustc_abi::{
    Align, BackendRepr, FieldIdx, FieldsShape, LayoutData, Size, VariantIdx, Variants,
};
use rustc_hir::definitions::DefPath;
use rustc_index::Idx;
use rustc_middle::infer::canonical::ir::inherent::AdtDef;
use rustc_middle::ty;
use rustc_middle::ty::layout::{LayoutError, TyAndLayout};
use rustc_middle::ty::{Ty, TyCtxt, TyKind};
use rustc_middle::util::Providers;
use rustc_target::callconv::{ArgAbi, ArgAttributes, FnAbi, IndirectMode, PassMode};

fn is_scalar_enum(layout: &TyAndLayout<'_>) -> bool {
    matches!(layout.backend_repr, BackendRepr::Scalar(_))
        && matches!(layout.layout.variants(), Variants::Multiple { .. })
        && matches!(layout.ty.kind(), TyKind::Adt(def, _) if def.is_enum()
            && def.variants().iter().all(|variant| variant.fields.is_empty()))
}

pub fn provide(providers: &mut Providers) {
    // rustc generally passes ADT's indirectly, but makes an exception for enums where all variants
    // have at most one scalar field and the enum uses a niche rather than a separate discriminant
    // (i.e. `Option<&T>`); in these cases the default `FnAbi` will want to pass such a value in
    // "direct mode" and as a scalar. However, for our implementation strategy of enums (without
    // type casting, null pointers or variable pointers) we want all enums in the function address
    // space to be behind an alloca and all interactions to be through pointers. Fieldless enums
    // with scalar layouts do not need payload pointers and can retain their scalar representation.
    // We adjust the remaining enum types to use "indirect" mode.

    fn adjust_fn_abi<'tcx>(
        tcx: TyCtxt<'tcx>,
        fn_abi: &'tcx FnAbi<'tcx, Ty<'tcx>>,
        entry_point: bool,
    ) -> &'tcx FnAbi<'tcx, Ty<'tcx>> {
        let adjusted_arg_abi = |arg: &ArgAbi<'tcx, Ty<'tcx>>| {
            let mut arg = arg.clone();

            if matches!(arg.mode, PassMode::Cast { .. }) {
                arg.mode = PassMode::Direct(ArgAttributes::new());
            }

            if matches!(arg.layout.layout.variants(), Variants::Multiple { .. })
                && !is_scalar_enum(&arg.layout)
                && !arg.layout.is_zst()
                && !matches!(arg.mode, PassMode::Indirect { .. } | PassMode::Ignore)
            {
                arg.mode = PassMode::Indirect {
                    attrs: ArgAttributes::new(),
                    address_space: None,
                    mode: IndirectMode::Pointer,
                };
            }

            if entry_point
                && matches!(arg.mode, PassMode::Indirect { .. })
                && matches!(arg.layout.ty.kind(), TyKind::Adt(def, _) if def.is_struct())
            {
                arg.mode = PassMode::Direct(ArgAttributes::new());
            }

            arg
        };

        tcx.arena.alloc(FnAbi {
            args: fn_abi.args.iter().map(adjusted_arg_abi).collect(),
            ret: adjusted_arg_abi(&fn_abi.ret),
            c_variadic: fn_abi.c_variadic,
            fixed_count: fn_abi.fixed_count,
            conv: fn_abi.conv,
            can_unwind: fn_abi.can_unwind,
        })
    }

    providers.queries.fn_abi_of_fn_ptr = |tcx, query| {
        let result = (rustc_interface::DEFAULT_QUERY_PROVIDERS
            .queries
            .fn_abi_of_fn_ptr)(tcx, query);

        Ok(adjust_fn_abi(tcx, result?, false))
    };

    // Both paths use the base provider: attribute deduction reruns native ABI sanity checks,
    // which do not apply to RISL's adjusted calling conventions.
    providers.queries.fn_abi_of_instance_no_deduced_attrs = |tcx, query| {
        let result = (rustc_interface::DEFAULT_QUERY_PROVIDERS
            .queries
            .fn_abi_of_instance_no_deduced_attrs)(tcx, query);

        let attrs =
            crate::attr::collect_risl_attributes(tcx, tcx.get_all_attrs(query.value.0.def_id()));
        let entry_point =
            attrs.compute.is_some() || attrs.vertex.is_some() || attrs.fragment.is_some();

        Ok(adjust_fn_abi(tcx, result?, entry_point))
    };
    providers.queries.fn_abi_of_instance_raw =
        providers.queries.fn_abi_of_instance_no_deduced_attrs;

    fn is_slice_iter_def(tcx: TyCtxt, def_path: DefPath) -> bool {
        let crate_sym = tcx.crate_name(def_path.krate);
        let crate_str = crate_sym.as_str();

        if crate_str != "core" && crate_str != "std" {
            return false;
        }

        let Some(slice_mod_path) = def_path.data.get(0) else {
            return false;
        };

        if slice_mod_path.as_sym(false).as_str() != "slice" {
            return false;
        }

        let Some(iter_mod_path) = def_path.data.get(1) else {
            return false;
        };

        if iter_mod_path.as_sym(false).as_str() != "iter" {
            return false;
        }

        let Some(ty_path) = def_path.data.get(2) else {
            return false;
        };

        let ty_sym = ty_path.as_sym(false);
        let ty_str = ty_sym.as_str();

        ty_str == "Iter" || ty_str == "IterMut"
    }

    fn layout_of<'tcx>(
        tcx: TyCtxt<'tcx>,
        query: ty::PseudoCanonicalInput<'tcx, Ty<'tcx>>,
    ) -> Result<TyAndLayout<'tcx>, &'tcx LayoutError<'tcx>> {
        let ty::PseudoCanonicalInput {
            typing_env,
            value: ty,
        } = query;

        if let TyKind::Adt(def, generic_args) = ty.kind() {
            if tcx.is_diagnostic_item(rustc_span::Symbol::intern("ArrayIntoIter"), def.def_id()) {
                let Some(count) = generic_args.const_at(1).try_to_target_usize(tcx) else {
                    return (rustc_interface::DEFAULT_QUERY_PROVIDERS.queries.layout_of)(
                        tcx, query,
                    );
                };

                if count > u32::MAX as u64 {
                    tcx.dcx()
                        .fatal("array iterator capacity exceeds RISL's 32-bit index range");
                }

                let array_ty = Ty::new_array(tcx, generic_args.type_at(0), count);
                let array = tcx.layout_of(typing_env.as_query_input(array_ty))?;
                let align = array.align.max(Align::EIGHT);
                let data_offset = Size::from_bytes(16).align_to(array.align);
                let size = (data_offset + array.size)
                    .max(Size::from_bytes(24))
                    .align_to(align);
                let layout = tcx.mk_layout(LayoutData {
                    fields: FieldsShape::Arbitrary {
                        offsets: rustc_index::IndexVec::from_raw(vec![
                            Size::ZERO,
                            Size::from_bytes(8),
                            data_offset,
                        ]),
                        in_memory_order: rustc_index::IndexVec::from_raw(vec![
                            FieldIdx::new(0),
                            FieldIdx::new(1),
                            FieldIdx::new(2),
                        ]),
                    },
                    variants: Variants::Single {
                        index: VariantIdx::new(0),
                    },
                    backend_repr: BackendRepr::Memory { sized: true },
                    largest_niche: None,
                    uninhabited: false,
                    trivial_abi: false,
                    align,
                    size,
                    max_repr_align: None,
                    unadjusted_abi_align: align,
                    randomization_seed: Default::default(),
                });

                return Ok(TyAndLayout { ty, layout });
            }

            let def_path = tcx.def_path(def.def_id());

            if is_slice_iter_def(tcx, def_path) {
                let layout = LayoutData {
                    fields: FieldsShape::Arbitrary {
                        offsets: rustc_index::IndexVec::from_raw(vec![
                            Size::from_bytes(0),
                            Size::from_bytes(16),
                            Size::from_bytes(20),
                        ]),
                        in_memory_order: rustc_index::IndexVec::from_raw(vec![
                            FieldIdx::new(0),
                            FieldIdx::new(1),
                            FieldIdx::new(2),
                        ]),
                    },
                    variants: Variants::Single {
                        index: VariantIdx::new(0),
                    },
                    backend_repr: BackendRepr::Memory { sized: true },
                    largest_niche: None,
                    uninhabited: false,
                    trivial_abi: false,
                    align: Align::EIGHT,
                    size: Size::from_bytes(24),
                    max_repr_align: None,
                    unadjusted_abi_align: Align::EIGHT,
                    randomization_seed: Default::default(),
                };
                let layout = tcx.mk_layout(layout);

                return Ok(TyAndLayout { ty, layout });
            }
        }

        let mut layout = (rustc_interface::DEFAULT_QUERY_PROVIDERS.queries.layout_of)(tcx, query)?;

        // SLIR keeps payload-bearing enums explicit, even when rustc can encode them in a scalar
        // niche. Do not let enclosing structs and tuples inherit that scalar representation.
        if matches!(layout.layout.variants(), Variants::Multiple { .. })
            && !is_scalar_enum(&layout)
            && matches!(
                layout.backend_repr,
                BackendRepr::Scalar(_) | BackendRepr::ScalarPair { .. }
            )
        {
            let mut data = layout.layout.0.0.clone();
            data.backend_repr = BackendRepr::Memory { sized: true };
            layout.layout = tcx.mk_layout(data);
        }

        Ok(layout)
    }

    providers.queries.layout_of = layout_of;
}
