//! Lowers any [OpBranchSelectorToCase] nodes not merged by the pred-to-case-to-pred-merging pass
//! into standard [Switch] nodes.
//!
//! All [OpBranchSelectorToCase] result from the pred-to-case-extraction pass, the purpose of which
//! is to discover merging opportunities for the pred-to-case-to-pred merging pass. However, any
//! such [OpBranchSelectorToCase] that did not end up being merged must be transformed back to
//! [Switch] nodes before we convert to the SCF representation.

use crate::rvsdg::visit::region_nodes::RegionNodesVisitor;
use crate::rvsdg::{
    Connectivity, Node, NodeKind, Rvsdg, SimpleNode, ValueOrigin, ValueOutput, visit,
};
use crate::{Function, Module, ty};

struct NodeCollector<'a> {
    candidates: &'a mut Vec<Node>,
}

impl RegionNodesVisitor for NodeCollector<'_> {
    fn visit_node(&mut self, rvsdg: &Rvsdg, node: Node) {
        use NodeKind::*;
        use SimpleNode::*;

        match rvsdg[node].kind() {
            Simple(OpBranchSelectorToCase(_)) => self.candidates.push(node),
            _ => (),
        }

        visit::region_nodes::visit_node(self, rvsdg, node);
    }
}

fn try_switchify_pred_to_case(rvsdg: &mut Rvsdg, node: Node) {
    use NodeKind::*;
    use SimpleNode::*;

    let region = rvsdg[node].region();
    let (encoding, result_ty, cases) = {
        let Simple(OpBranchSelectorToCase(data)) = rvsdg[node].kind() else {
            return;
        };

        (data.encoding(), data.result_ty(), data.cases().to_vec())
    };
    let predicate_input = rvsdg[node].value_inputs()[0];

    let switch_node = rvsdg.add_switch(
        region,
        vec![predicate_input],
        vec![ValueOutput::new(result_ty)],
        None,
    );

    for case_value in cases {
        let branch_region = rvsdg.add_switch_branch(switch_node);

        let const_node = match result_ty {
            _ if result_ty.is_discriminant() => rvsdg.add_const_discriminant(
                branch_region,
                case_value
                    .try_cast_discriminant(encoding)
                    .expect("branch case must fit its discriminant encoding"),
            ),
            ty::TY_U32 => rvsdg.add_const_u32(
                branch_region,
                case_value
                    .decode_u32(encoding.size)
                    .expect("unsigned branch case must fit a u32"),
            ),
            ty::TY_I32 => rvsdg.add_const_i32(
                branch_region,
                case_value
                    .decode_i32(encoding.size)
                    .expect("signed branch case must fit an i32"),
            ),
            _ => panic!("invalid result ty"),
        };

        rvsdg.reconnect_region_result(
            branch_region,
            0,
            ValueOrigin::Output {
                producer: const_node,
                output: 0,
            },
        );
    }

    rvsdg.reconnect_value_users(
        region,
        ValueOrigin::Output {
            producer: node,
            output: 0,
        },
        ValueOrigin::Output {
            producer: switch_node,
            output: 0,
        },
    );

    rvsdg.remove_node(node);
}

pub struct SwitchifyPredToCase {
    candidates: Vec<Node>,
}

impl SwitchifyPredToCase {
    pub fn new() -> Self {
        Self {
            candidates: Vec::new(),
        }
    }

    pub fn switchify_in_fn(&mut self, rvsdg: &mut Rvsdg, function: Function) {
        let fn_node = rvsdg
            .get_function_node(function)
            .expect("function not registered");
        let mut collector = NodeCollector {
            candidates: &mut self.candidates,
        };

        collector.visit_node(rvsdg, fn_node);

        for node in self.candidates.drain(..) {
            try_switchify_pred_to_case(rvsdg, node);
        }
    }
}

pub fn transform_entry_points(module: &Module, rvsdg: &mut Rvsdg) {
    let mut switchifier = SwitchifyPredToCase::new();

    for (function, _) in module.entry_points.iter() {
        switchifier.switchify_in_fn(rvsdg, function);
    }
}

#[cfg(test)]
mod tests {
    use std::iter;

    use super::*;
    use crate::rvsdg::{ValueInput, ValueOrigin};
    use crate::ty::{
        EnumDiscriminant, Int, IntSize, TY_BOOL, TY_DISCRIMINANT_I8, TY_DUMMY, TY_I32,
        TY_PREDICATE, TY_U32,
    };
    use crate::{BranchCase, FnSig, Symbol};

    #[test]
    fn test_switchify_pred_to_case() {
        let mut module = Module::new(Symbol::from_ref(""));
        let function = Function {
            name: Symbol::from_ref("test"),
            module: Symbol::from_ref(""),
        };

        module.fn_sigs.register(
            function,
            FnSig {
                name: Default::default(),
                ty: TY_DUMMY,
                args: vec![],
                ret_ty: Some(TY_U32),
            },
        );

        let mut rvsdg = Rvsdg::new(module.ty.clone());

        let (_, region) = rvsdg.register_function(&module, function, iter::empty());

        let bool_node = rvsdg.add_const_bool(region, false);
        let bool_pred_node =
            rvsdg.add_op_bool_to_branch_selector(region, ValueInput::output(TY_BOOL, bool_node, 0));

        let cases = [10u32, 20, 30].map(BranchCase::from);
        let pred_to_case_node = rvsdg.add_op_branch_selector_to_case(
            region,
            ValueInput::output(TY_PREDICATE, bool_pred_node, 0),
            ty::Int::U32,
            TY_U32,
            cases,
        );

        rvsdg.reconnect_region_result(
            region,
            0,
            ValueOrigin::Output {
                producer: pred_to_case_node,
                output: 0,
            },
        );

        let mut switchifier = SwitchifyPredToCase::new();
        switchifier.switchify_in_fn(&mut rvsdg, function);

        let result_origin = rvsdg[region].value_results()[0].origin;
        let ValueOrigin::Output {
            producer: switch_node,
            output: 0,
        } = result_origin
        else {
            panic!("region result should be connected to a switch node");
        };

        let switch_data = rvsdg[switch_node].expect_switch();

        assert_eq!(switch_data.branches().len(), 3);

        for (i, &expected_case) in cases.iter().enumerate() {
            let branch_region = switch_data.branches()[i];
            let branch_result = rvsdg[branch_region].value_results()[0].origin;

            let ValueOrigin::Output {
                producer: const_node,
                output: 0,
            } = branch_result
            else {
                panic!("branch result should be connected to a const node");
            };

            let const_data = rvsdg[const_node].expect_const_u32();

            assert_eq!(BranchCase::from(const_data.value()), expected_case);
        }

        assert!(
            !rvsdg.is_live_node(pred_to_case_node),
            "the pred-to-case node should be removed"
        );
    }

    #[test]
    fn preserves_i8_discriminant_literals_and_native_bits() {
        let mut module = Module::new(Symbol::from_ref(""));
        let function = Function {
            name: Symbol::from_ref("test"),
            module: Symbol::from_ref(""),
        };

        module.fn_sigs.register(
            function,
            FnSig {
                name: function.name,
                ty: TY_DUMMY,
                args: vec![],
                ret_ty: Some(TY_DISCRIMINANT_I8),
            },
        );

        let mut rvsdg = Rvsdg::new(module.ty.clone());

        let (_, region) = rvsdg.register_function(&module, function, iter::empty());

        let predicate = rvsdg.add_const_predicate(region, 0);
        let predicate_input = ValueInput::output(TY_PREDICATE, predicate, 0);
        let encoding = Int {
            size: IntSize::I8,
            signed: true,
        };
        let op_branch_selector_to_case = rvsdg.add_op_branch_selector_to_case(
            region,
            predicate_input,
            encoding,
            TY_DISCRIMINANT_I8,
            [BranchCase::from(-1i8), BranchCase::from(7i8)],
        );

        rvsdg.reconnect_region_result(
            region,
            0,
            ValueOrigin::Output {
                producer: op_branch_selector_to_case,
                output: 0,
            },
        );

        try_switchify_pred_to_case(&mut rvsdg, op_branch_selector_to_case);

        let ValueOrigin::Output {
            producer: switch,
            output: 0,
        } = rvsdg[region].value_results()[0].origin
        else {
            panic!("expected a switch output")
        };
        let data = rvsdg[switch].expect_switch();

        assert_eq!(data.value_outputs()[0].ty, TY_DISCRIMINANT_I8);
        assert_eq!(data.value_inputs(), &[predicate_input]);
        assert_eq!(data.branches().len(), 2);
        assert!(!rvsdg.is_live_node(op_branch_selector_to_case));

        let ValueOrigin::Output {
            producer: negative,
            output: 0,
        } = rvsdg[data.branches()[0]].value_results()[0].origin
        else {
            panic!("expected a constant output")
        };

        assert_eq!(
            rvsdg[negative].expect_const_discriminant().value(),
            EnumDiscriminant {
                value: 255,
                ty: encoding
            }
        );

        let ValueOrigin::Output {
            producer: positive,
            output: 0,
        } = rvsdg[data.branches()[1]].value_results()[0].origin
        else {
            panic!("expected a constant output")
        };

        assert_eq!(
            rvsdg[positive].expect_const_discriminant().value(),
            EnumDiscriminant {
                value: 7,
                ty: encoding
            }
        );
    }

    #[test]
    fn sign_extends_narrow_cases_for_integer_results() {
        let mut module = Module::new(Symbol::from_ref(""));
        let function = Function {
            name: Symbol::from_ref("test"),
            module: Symbol::from_ref(""),
        };

        module.fn_sigs.register(
            function,
            FnSig {
                name: function.name,
                ty: TY_DUMMY,
                args: vec![],
                ret_ty: Some(TY_I32),
            },
        );

        let mut rvsdg = Rvsdg::new(module.ty.clone());

        let (_, region) = rvsdg.register_function(&module, function, iter::empty());

        let predicate = rvsdg.add_const_predicate(region, 0);
        let predicate_input = ValueInput::output(TY_PREDICATE, predicate, 0);
        let op_branch_selector_to_case = rvsdg.add_op_branch_selector_to_case(
            region,
            predicate_input,
            Int {
                size: IntSize::I8,
                signed: true,
            },
            TY_I32,
            [BranchCase::from(-1i8), BranchCase::from(i8::MIN)],
        );

        rvsdg.reconnect_region_result(
            region,
            0,
            ValueOrigin::Output {
                producer: op_branch_selector_to_case,
                output: 0,
            },
        );

        try_switchify_pred_to_case(&mut rvsdg, op_branch_selector_to_case);

        let ValueOrigin::Output {
            producer: switch,
            output: 0,
        } = rvsdg[region].value_results()[0].origin
        else {
            panic!("expected a switch output")
        };
        let data = rvsdg[switch].expect_switch();

        assert_eq!(data.value_outputs()[0].ty, TY_I32);
        assert_eq!(data.branches().len(), 2);

        let ValueOrigin::Output {
            producer: negative_one,
            output: 0,
        } = rvsdg[data.branches()[0]].value_results()[0].origin
        else {
            panic!("expected a constant output")
        };

        assert_eq!(rvsdg[negative_one].expect_const_i32().value(), -1);

        let ValueOrigin::Output {
            producer: minimum,
            output: 0,
        } = rvsdg[data.branches()[1]].value_results()[0].origin
        else {
            panic!("expected a constant output")
        };

        assert_eq!(rvsdg[minimum].expect_const_i32().value(), -128);
    }
}
