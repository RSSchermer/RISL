use serde::{Deserialize, Serialize};

use crate::intrinsic::{Intrinsic, expect_three_args};
use crate::ty::{ScalarKind, TY_BOOL, Type, TypeKind, TypeRegistry};

/// Selects the second argument when the condition is true, or the third argument otherwise.
#[derive(Clone, PartialEq, Serialize, Deserialize, Debug)]
pub struct OpSelect;

impl Intrinsic for OpSelect {
    fn process_args(
        &self,
        ty_registry: &TypeRegistry,
        args: impl IntoIterator<Item = Type>,
    ) -> Result<Option<Type>, String> {
        let (cond, then_val, else_val) = expect_three_args!("select", args);

        if then_val != else_val {
            return Err(format!(
                "intrinsic `select` expects both values to have the same type, found `{}` and `{}`",
                then_val.to_string(ty_registry),
                else_val.to_string(ty_registry)
            ));
        }

        let value_kind = ty_registry.kind(then_val);

        if !then_val.is_scalar() && !then_val.is_discriminant() && !value_kind.is_vector() {
            return Err(format!(
                "intrinsic `select` expects scalar, vector or discriminant values, found `{}`",
                then_val.to_string(ty_registry)
            ));
        }

        if cond == TY_BOOL {
            return Ok(Some(then_val));
        }

        if let (TypeKind::Vector(mask), TypeKind::Vector(value)) =
            (&*ty_registry.kind(cond), &*value_kind)
            && mask.scalar == ScalarKind::Bool
            && mask.size == value.size
        {
            return Ok(Some(then_val));
        }

        Err(format!(
            "intrinsic `select` expects a boolean condition or a boolean vector matching the value \
            width, found condition `{}` for values of type `{}`",
            cond.to_string(ty_registry),
            then_val.to_string(ty_registry)
        ))
    }

    fn affects_state(&self) -> bool {
        false
    }
}
