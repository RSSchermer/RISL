use crate::rvsdg::analyse::scalar_constant::ScalarConstant;
use crate::rvsdg::visit::region_nodes::RegionNodesVisitor;
use crate::rvsdg::{Connectivity, Node, NodeKind, Rvsdg, ValueOrigin, visit};
use crate::ty::Int;
use crate::{Function, Module, ty};

struct NodeCollector<'a> {
    candidates: &'a mut Vec<Node>,
}

impl RegionNodesVisitor for NodeCollector<'_> {
    fn visit_node(&mut self, rvsdg: &Rvsdg, node: Node) {
        use NodeKind::*;

        match rvsdg[node].kind() {
            Switch(_) => self.candidates.push(node),
            _ => (),
        }

        visit::region_nodes::visit_node(self, rvsdg, node);
    }
}

fn try_extract_pred_to_case(rvsdg: &mut Rvsdg, switch_node: Node) {
    let region = rvsdg[switch_node].region();
    let data = rvsdg[switch_node].expect_switch();
    let predicate_input = data.value_inputs()[0];
    let output_count = data.value_outputs().len();
    let branch_count = data.branches().len();

    let mut cases = Vec::with_capacity(branch_count);

    for output in 0..output_count {
        cases.clear();

        let data = rvsdg[switch_node].expect_switch();
        let result_ty = data.value_outputs()[output].ty;

        let encoding = match result_ty {
            ty::TY_U32 => Int::U32,
            ty::TY_I32 => Int::I32,
            _ if result_ty.is_discriminant() => rvsdg.ty().kind(result_ty).expect_discriminant(),
            // Only integer and discriminant outputs can be cases, so skip this output
            _ => continue,
        };

        for branch in data.branches() {
            if let ValueOrigin::Output {
                producer,
                output: 0,
            } = rvsdg[*branch].value_results()[output].origin
                && rvsdg[producer].value_outputs()[0].ty == result_ty
                && let Some(case) = ScalarConstant::from_node(rvsdg, producer, 0)
                    .and_then(ScalarConstant::case_encoding)
            {
                cases.push(case);
            }
        }

        if cases.len() == branch_count {
            let pred_to_case = rvsdg.add_op_branch_selector_to_case(
                region,
                predicate_input,
                encoding,
                result_ty,
                cases.clone(),
            );

            rvsdg.reconnect_value_users(
                region,
                ValueOrigin::Output {
                    producer: switch_node,
                    output: output as u32,
                },
                ValueOrigin::Output {
                    producer: pred_to_case,
                    output: 0,
                },
            );
        }
    }
}

pub struct PredToCaseExtractor {
    candidates: Vec<Node>,
}

impl PredToCaseExtractor {
    pub fn new() -> Self {
        Self {
            candidates: Vec::new(),
        }
    }

    pub fn extract_in_fn(&mut self, rvsdg: &mut Rvsdg, function: Function) {
        let fn_node = rvsdg
            .get_function_node(function)
            .expect("function not registered");
        let mut collector = NodeCollector {
            candidates: &mut self.candidates,
        };

        collector.visit_node(rvsdg, fn_node);

        for node in self.candidates.drain(..) {
            try_extract_pred_to_case(rvsdg, node);
        }
    }
}

pub fn transform_entry_points(module: &Module, rvsdg: &mut Rvsdg) {
    let mut extractor = PredToCaseExtractor::new();

    for (function, _) in module.entry_points.iter() {
        extractor.extract_in_fn(rvsdg, function);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rvsdg::{ValueInput, ValueOutput};
    use crate::ty::{EnumDiscriminant, IntSize, TY_DISCRIMINANT_I8, TY_DUMMY, TY_PREDICATE};
    use crate::{BranchCase, FnSig, Symbol};

    #[test]
    fn extracts_i8_discriminants_with_native_case_bits() {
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

        let (_, region) = rvsdg.register_function(&module, function, vec![]);

        let encoding = Int {
            size: IntSize::I8,
            signed: true,
        };

        let predicate = rvsdg.add_const_predicate(region, 0);
        let switch = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, predicate, 0)],
            vec![ValueOutput::new(TY_DISCRIMINANT_I8)],
            None,
        );

        let branch_0 = rvsdg.add_switch_branch(switch);
        let negative = rvsdg.add_const_discriminant(
            branch_0,
            EnumDiscriminant {
                value: 255,
                ty: encoding,
            },
        );
        rvsdg.reconnect_region_result(
            branch_0,
            0,
            ValueOrigin::Output {
                producer: negative,
                output: 0,
            },
        );

        let branch_1 = rvsdg.add_switch_branch(switch);
        let positive = rvsdg.add_const_discriminant(
            branch_1,
            EnumDiscriminant {
                value: 7,
                ty: encoding,
            },
        );
        rvsdg.reconnect_region_result(
            branch_1,
            0,
            ValueOrigin::Output {
                producer: positive,
                output: 0,
            },
        );

        rvsdg.reconnect_region_result(
            region,
            0,
            ValueOrigin::Output {
                producer: switch,
                output: 0,
            },
        );

        try_extract_pred_to_case(&mut rvsdg, switch);

        let ValueOrigin::Output {
            producer: helper,
            output: 0,
        } = rvsdg[region].value_results()[0].origin
        else {
            panic!("expected a node output")
        };
        let data = rvsdg[helper].expect_op_branch_selector_to_case();

        assert_eq!(rvsdg[helper].value_outputs()[0].ty, TY_DISCRIMINANT_I8);
        assert_eq!(data.encoding(), encoding);
        assert_eq!(
            data.cases(),
            &[BranchCase::from(-1i8), BranchCase::from(7i8)]
        );
        assert_eq!(data.value_inputs()[0], rvsdg[switch].value_inputs()[0]);
    }

    #[test]
    fn does_not_extract_nonconstant_discriminant_output() {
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

        let (_, region) = rvsdg.register_function(&module, function, vec![]);

        let predicate = rvsdg.add_const_predicate(region, 0);
        let switch = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, predicate, 0)],
            vec![ValueOutput::new(TY_DISCRIMINANT_I8)],
            None,
        );

        let branch_0 = rvsdg.add_switch_branch(switch);
        let constant = rvsdg.add_const_discriminant(
            branch_0,
            EnumDiscriminant {
                value: 255,
                ty: Int {
                    size: IntSize::I8,
                    signed: true,
                },
            },
        );
        rvsdg.reconnect_region_result(
            branch_0,
            0,
            ValueOrigin::Output {
                producer: constant,
                output: 0,
            },
        );

        let branch_1 = rvsdg.add_switch_branch(switch);
        let nonconstant = rvsdg.add_const_fallback(branch_1, TY_DISCRIMINANT_I8);
        rvsdg.reconnect_region_result(
            branch_1,
            0,
            ValueOrigin::Output {
                producer: nonconstant,
                output: 0,
            },
        );

        rvsdg.reconnect_region_result(
            region,
            0,
            ValueOrigin::Output {
                producer: switch,
                output: 0,
            },
        );
        try_extract_pred_to_case(&mut rvsdg, switch);

        assert_eq!(
            rvsdg[region].value_results()[0].origin,
            ValueOrigin::Output {
                producer: switch,
                output: 0,
            }
        );
    }
}
