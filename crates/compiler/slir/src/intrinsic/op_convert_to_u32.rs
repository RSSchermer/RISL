use serde::{Deserialize, Serialize};

use crate::intrinsic::{Intrinsic, expect_one_arg};
use crate::ty::{TY_U32, Type, TypeRegistry};

#[derive(Clone, PartialEq, Serialize, Deserialize, Debug)]
pub struct OpConvertToU32;

impl Intrinsic for OpConvertToU32 {
    fn process_args(
        &self,
        ty_registry: &TypeRegistry,
        args: impl IntoIterator<Item = Type>,
    ) -> Result<Option<Type>, String> {
        let arg = expect_one_arg!("op-convert-to-u32", args);

        if !arg.is_scalar() && !arg.is_discriminant() {
            return Err(format!(
                "convert-to-u32 operations expected a scalar or discriminant, found \
                `{}`",
                arg.to_string(ty_registry)
            ));
        };

        Ok(Some(TY_U32))
    }

    fn affects_state(&self) -> bool {
        false
    }
}
