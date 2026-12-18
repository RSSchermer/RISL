use rustc_public::mir::Body;
use rustc_public::mir::mono::Instance;
use rustc_public::ty::{FnDef, GenericArgs};

use super::BackendTypes;

pub trait MiscCodegenMethods: BackendTypes {
    fn instance_body(&self, instance: Instance) -> Option<Body>;
    fn get_fn(&self, instance: &Instance) -> Self::Function;
    fn get_fn_addr(&self, instance: &Instance) -> Self::Value;
    fn resolve_instance(&self, fn_def: FnDef, args: &GenericArgs) -> Instance;
}
