use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::{OnceLock, RwLock};

use rustc_hash::FxHashMap;
use rustc_hir::def::DefKind;
use rustc_hir::{ItemId, Mod};
use rustc_middle::ty::{EarlyBinder, TyCtxt, TypingEnv};
use rustc_public::mir::Body;
use rustc_public::mir::mono::Instance;
use rustc_public::rustc_internal::{internal, stable};
use rustc_span::Symbol;
use rustc_span::def_id::{CrateNum, DefId, LOCAL_CRATE, LocalDefId, LocalModId};

use crate::core_shim::{ShimDefLookup, is_core_shim_crate, resolve_shim_def_lookup};
use crate::hir_ext::{ExtendedItem, HirExt, ModExt};
use crate::hir_ext_build;

pub fn instance_body(tcx: TyCtxt<'_>, instance: Instance) -> Option<Body> {
    instance.body().or_else(|| {
        let instance = internal(tcx, instance);
        if !matches!(tcx.def_kind(instance.def_id()), DefKind::Ctor(..)) {
            return None;
        }

        // Upstream constructors have mir_for_ctfe, but the public bridge checks for optimized_mir.
        let body = tcx.instance_mir(instance.def).clone();
        let body = instance.instantiate_mir_and_normalize_erasing_regions(
            tcx,
            TypingEnv::fully_monomorphized(),
            EarlyBinder::bind(tcx, body),
        );

        // Constructor bodies only move their arguments into an aggregate; no constants to evaluate.
        Some(stable(&body))
    })
}

pub fn crate_slir_module_name(tcx: TyCtxt, crate_num: CrateNum) -> String {
    let crate_name = tcx.crate_name(crate_num);
    let extra = if crate_num == LOCAL_CRATE {
        &tcx.sess.opts.cg.extra_filename
    } else {
        tcx.extra_filename(crate_num)
    };

    format!("{}{}", crate_name, extra)
}

pub fn generate_crate_slir_module_name_to_crate_num(tcx: TyCtxt) -> FxHashMap<String, CrateNum> {
    let mut crate_name_to_num = FxHashMap::default();

    for crate_num in tcx.crates(()) {
        crate_name_to_num.insert(crate_slir_module_name(tcx, *crate_num), *crate_num);
    }

    crate_name_to_num
}

pub struct RislContext<'tcx> {
    tcx: TyCtxt<'tcx>,
    hir_ext: HirExt,
    crate_slir_module_name_to_crate_num: FxHashMap<String, CrateNum>,
    current_crate_is_core_shim_crate: bool,
    shim_def_lookup: OnceLock<ShimDefLookup>,
    gpu_ty_decl_cache: RwLock<FxHashMap<DefId, bool>>,
}

impl<'tcx> RislContext<'tcx> {
    pub fn new(tcx: TyCtxt<'tcx>) -> Self {
        RislContext {
            tcx,
            hir_ext: hir_ext_build::build(tcx),
            crate_slir_module_name_to_crate_num: generate_crate_slir_module_name_to_crate_num(tcx),
            current_crate_is_core_shim_crate: is_core_shim_crate(tcx),
            shim_def_lookup: OnceLock::new(),
            gpu_ty_decl_cache: RwLock::new(FxHashMap::default()),
        }
    }

    pub fn tcx(&self) -> TyCtxt<'tcx> {
        self.tcx
    }

    pub fn shim_def_lookup(&self) -> &ShimDefLookup {
        self.shim_def_lookup
            .get_or_init(|| resolve_shim_def_lookup(self))
    }

    /// Whether the current crate is the core-shim crate.
    pub fn current_crate_is_core_shim_crate(&self) -> bool {
        self.current_crate_is_core_shim_crate
    }

    pub fn crate_slir_module_name(&self, crate_num: CrateNum) -> String {
        crate_slir_module_name(self.tcx, crate_num)
    }

    pub fn crate_num_for_crate_slir_module_name(&self, name: &str) -> CrateNum {
        *self
            .crate_slir_module_name_to_crate_num
            .get(name)
            .expect("crate not found")
    }

    pub fn hir_ext(&self) -> &HirExt {
        &self.hir_ext
    }

    /// Whether a type declaration has an explicit or implicit GPU effect.
    ///
    /// Explicit here refers to type declarations marked with the `#[gpu]` attribute, and implicit
    /// refers to types declarations inside shader modules.
    ///
    /// This does not validate the type's GPU-compatibility; the expectation is that separate
    /// validation checks will verify that a GPU type declaration is GPU-compatible.
    pub fn is_gpu_ty_decl(&self, def_id: DefId) -> bool {
        if let Some(result) = self.gpu_ty_decl_cache.read().unwrap().get(&def_id).copied() {
            return result;
        }

        let tcx = self.tcx;
        let namespace = Symbol::intern("rislc");

        if tcx
            .tool_attrs(def_id, &[namespace, Symbol::intern("gpu")])
            .next()
            .is_some()
        {
            self.gpu_ty_decl_cache.write().unwrap().insert(def_id, true);

            return true;
        }

        let mut parent = tcx.opt_parent(def_id);

        while let Some(parent_id) = parent {
            if tcx
                .tool_attrs(parent_id, &[namespace, Symbol::intern("shader_module")])
                .next()
                .is_some()
            {
                self.gpu_ty_decl_cache.write().unwrap().insert(def_id, true);

                return true;
            }

            parent = tcx.opt_parent(parent_id);
        }

        self.gpu_ty_decl_cache
            .write()
            .unwrap()
            .insert(def_id, false);

        false
    }

    pub fn extended_item<'ext>(&'ext self, item_id: ItemId) -> Option<ExtendedItem<'tcx, 'ext>> {
        self.hir_ext.extend_item(self.tcx.hir_item(item_id))
    }

    pub fn extended_module<'ext>(
        &'ext self,
        id: LocalModId,
    ) -> Option<(&'tcx Mod<'tcx>, &'ext ModExt)> {
        self.hir_ext.get_mod_ext(id).map(|ext| {
            let (mod_, _) = self.tcx.hir_get_module(id);

            (mod_, ext)
        })
    }

    pub fn shader_module_name(&self, module_id: DefId) -> String {
        let crate_name = self.tcx().crate_name(module_id.krate);
        let extra = if module_id.is_local() {
            self.tcx().sess.opts.cg.extra_filename.as_str()
        } else {
            self.tcx().extra_filename(module_id.krate)
        };

        format!(
            "{}-{}{}",
            crate_name,
            self.tcx().def_path_str(module_id),
            extra
        )
    }

    /// Generates a path for the codegen results for the shader module identified by the
    /// `module_id`.
    pub fn shader_artifact_file_path(&self, module_id: LocalDefId) -> PathBuf {
        let output_dir = self
            .tcx()
            .sess
            .io
            .output_dir
            .clone()
            .expect("no output directory specified");
        let filename = format!("{}.slir", self.shader_module_name(module_id.to_def_id()));

        output_dir.join(filename)
    }

    /// Creates a shader-module-artifact-mapping (SMAM) for the local crate.
    ///
    /// Maps shader module IDs to their codegen result files. Dependencies may fulfil shader codegen
    /// requests by looking up codegen artifacts through a dependent crate's SMAM.
    pub fn local_smam(&self) -> FxHashMap<u32, OsString> {
        let mut mapping = FxHashMap::default();

        for (mod_id, mod_ext) in &self.hir_ext().mod_ext {
            if mod_ext.is_shader_module && !self.tcx.is_unreachable_local_definition(*mod_id) {
                let index = mod_id.to_def_id().index.as_u32();
                let path = self
                    .shader_artifact_file_path(mod_id.to_local_def_id())
                    .into_os_string();

                mapping.insert(index, path);
            }
        }

        mapping
    }

    /// Resolves the rlib file path for a given `dependency` crate.
    ///
    /// If the `rlib` source is not directly available, this method attempts to derive the rlib
    /// path from the `.rmeta` path.
    ///
    /// In vanilla Rust builds that don't involve a linking stage, a consuming crate may start
    /// compilation with only a dependency's `.rmeta` available and the dependency's `.rlib` still
    /// pending; this is referred to as "build pipelining". `rislc` differs here: during the RISL
    /// phase we always create the `.rlib` for a crate alongside its `.rmeta`, regardless of
    /// pipelining. Therefore, though rustc's default machinery will fail to resolve the `.rlib`, we
    /// can reliably resolve it by constructing the `.rlib` path from the `.rmeta` path.
    pub fn resolve_risl_rlib_path(&self, dependency: CrateNum) -> PathBuf {
        let source = self.tcx.used_crate_source(dependency);

        if let Some(rlib) = &source.rlib {
            rlib.clone()
        } else if let Some(rmeta) = &source.rmeta {
            let rlib_path = rmeta.with_extension("rlib");

            if rlib_path.exists() {
                rlib_path
            } else {
                panic!(
                    "failed to find rlib for crate `{}` (found rmeta at `{:?}` but no rlib at \
                    `{:?}`)",
                    self.tcx.crate_name(dependency),
                    rmeta,
                    rlib_path
                );
            }
        } else {
            panic!(
                "failed to find source for crate `{}`",
                self.tcx.crate_name(dependency)
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use rustc_driver::{Callbacks, Compilation, compiler_entrypoint};
    use rustc_interface::interface;
    use rustc_middle::ty::{self, GenericArgs};
    use rustc_public::rustc_internal::run;

    use super::*;

    struct TestCallbacks {
        check: for<'tcx> fn(TyCtxt<'tcx>),
        checked: bool,
    }

    impl Callbacks for TestCallbacks {
        fn after_analysis<'tcx>(
            &mut self,
            _compiler: &interface::Compiler,
            tcx: TyCtxt<'tcx>,
        ) -> Compilation {
            run(tcx, || (self.check)(tcx)).unwrap();
            self.checked = true;
            Compilation::Stop
        }
    }

    #[test]
    fn upstream_constructor_bodies_are_monomorphized() {
        with_tcx(
            r#"
            pub fn option(value: u32) -> Option<u32> { Some(value) }
            pub fn result(value: [u32; 3]) -> Result<(), [u32; 3]> { Err(value) }
            pub fn tuple(value: u32) -> core::num::Wrapping<u32> { core::num::Wrapping(value) }
            unsafe extern "C" { pub fn missing(); }
            "#,
            |tcx| {
                let mut constructors = 0;
                for item in tcx.hir_crate_items(()).free_items() {
                    let def_id = item.owner_id.to_def_id();
                    if tcx.def_kind(def_id) != DefKind::Fn {
                        continue;
                    }
                    let instance = stable(ty::Instance::new_raw(def_id, GenericArgs::empty()));
                    assert!(instance.body().is_some());
                    assert!(instance_body(tcx, instance).is_some());

                    let signature = tcx.fn_sig(def_id).instantiate_identity().skip_binder();
                    let output = signature.output();
                    let ty::Adt(adt, args) = output.kind() else {
                        panic!("expected constructor return type");
                    };
                    let variant = adt
                        .variants()
                        .iter()
                        .rev()
                        .find(|variant| variant.ctor.is_some())
                        .unwrap();
                    let ctor = stable(ty::Instance::new_raw(variant.ctor.unwrap().1, args));
                    assert!(ctor.body().is_none());

                    let body = instance_body(tcx, ctor).expect("upstream constructor MIR");
                    assert_eq!(body.locals()[0].ty, stable(output));
                    assert_eq!(body.locals()[1].ty, stable(signature.inputs()[0]));
                    constructors += 1;
                }
                assert_eq!(constructors, 3);

                let missing = tcx.hir_crate_items(()).foreign_items().next().unwrap();
                let instance = stable(ty::Instance::new_raw(
                    missing.owner_id.to_def_id(),
                    GenericArgs::empty(),
                ));
                assert!(instance.body().is_none());
                assert!(instance_body(tcx, instance).is_none());
            },
        );
    }

    #[test]
    fn pattern_type_fields_project_to_base() {
        use rustc_public::ty::{RigidTy, TyKind};

        use crate::stable_cg::TyAndLayout;

        with_tcx(
            "pub fn nonzero(value: core::num::NonZeroUsize) -> core::num::NonZeroUsize { value }",
            |tcx| {
                let item = tcx
                    .hir_crate_items(())
                    .free_items()
                    .find(|item| tcx.def_kind(item.owner_id) == DefKind::Fn)
                    .unwrap();
                let output = tcx
                    .fn_sig(item.owner_id.to_def_id())
                    .instantiate_identity()
                    .skip_binder()
                    .output();
                let nonzero = TyAndLayout::expect_from_ty(stable(output));
                let mut pattern = nonzero;
                while matches!(pattern.ty.kind(), TyKind::RigidTy(RigidTy::Adt(..))) {
                    assert_eq!(pattern.layout.fields.count(), 1);
                    pattern = pattern.field(0);
                }
                let TyKind::RigidTy(RigidTy::Pat(base, _)) = pattern.ty.kind() else {
                    panic!("expected a pattern type inside NonZeroUsize");
                };
                assert_eq!(pattern.layout.fields.count(), 1);

                let field = pattern.field(0);
                let base_layout = base.layout().unwrap().shape();
                assert_eq!(field.ty, base);
                assert_eq!(field.layout.size, base_layout.size);
                assert_eq!(field.layout.abi_align, base_layout.abi_align);
                assert!(std::panic::catch_unwind(|| pattern.field(1)).is_err());
            },
        );
    }

    fn with_tcx(source: &str, check: for<'tcx> fn(TyCtxt<'tcx>)) {
        let dir =
            tempfile::tempdir_in(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../target")).unwrap();
        let path = dir.path().join("test.rs");
        std::fs::write(&path, source).unwrap();
        let sysroot = std::process::Command::new("rustc")
            .args(["--print", "sysroot"])
            .output()
            .unwrap();
        assert!(sysroot.status.success());
        let args = vec![
            "rustc".into(),
            path.to_str().unwrap().into(),
            "--crate-type=lib".into(),
            "--sysroot".into(),
            String::from_utf8(sysroot.stdout).unwrap().trim().into(),
            "--out-dir".into(),
            dir.path().to_str().unwrap().into(),
        ];
        let mut callbacks = TestCallbacks {
            check,
            checked: false,
        };
        compiler_entrypoint(&args, &mut callbacks);
        assert!(callbacks.checked);
    }
}
