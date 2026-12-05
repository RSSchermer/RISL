use crate::BranchCase;
use crate::rvsdg::{Node, NodeKind, Region, Rvsdg, SimpleNode};
use crate::ty::EnumDiscriminant;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ScalarConstant {
    U32(u32),
    I32(i32),
    Discriminant(EnumDiscriminant),
    F32(u32),
    Bool(bool),
    Predicate(u32),
}

impl ScalarConstant {
    pub fn from_node(rvsdg: &Rvsdg, node: Node, output: u32) -> Option<Self> {
        if output != 0 {
            return None;
        }

        match rvsdg[node].kind() {
            NodeKind::Simple(SimpleNode::ConstU32(value)) => Some(Self::U32(value.value())),
            NodeKind::Simple(SimpleNode::ConstI32(value)) => Some(Self::I32(value.value())),
            NodeKind::Simple(SimpleNode::ConstDiscriminant(value)) => {
                Some(Self::Discriminant(value.value()))
            }
            NodeKind::Simple(SimpleNode::ConstF32(value)) => {
                Some(Self::F32(value.value().to_bits()))
            }
            NodeKind::Simple(SimpleNode::ConstBool(value)) => Some(Self::Bool(value.value())),
            NodeKind::Simple(SimpleNode::ConstPredicate(value)) => {
                Some(Self::Predicate(value.value()))
            }
            _ => None,
        }
    }

    pub fn add_to_region(self, rvsdg: &mut Rvsdg, region: Region) -> Node {
        match self {
            Self::U32(value) => rvsdg.add_const_u32(region, value),
            Self::I32(value) => rvsdg.add_const_i32(region, value),
            Self::Discriminant(value) => rvsdg.add_const_discriminant(region, value),
            Self::F32(value) => rvsdg.add_const_f32(region, f32::from_bits(value)),
            Self::Bool(value) => rvsdg.add_const_bool(region, value),
            Self::Predicate(value) => rvsdg.add_const_predicate(region, value),
        }
    }

    pub fn case_encoding(self) -> Option<BranchCase> {
        match self {
            Self::U32(value) => Some(BranchCase::from(value)),
            Self::I32(value) => Some(BranchCase::from(value)),
            Self::Discriminant(value) => Some(BranchCase::from(value.value)),
            _ => None,
        }
    }
}
