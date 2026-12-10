//! This module implements the branch-selector normalization transform.
//!
//! Branch-selector normalization ensures that every [SwitchNode][0] connects directly (without
//! intermediate connections) to a node that produces its branch-selector, and that the
//! [SwitchNode][0] is this node's only user. After [dead_value_elimination][1], this achieves an
//! RVSDG that is in "predicate continuation form", as described by [Bahmann et al., 2015][2].
//!
//! Predicate continuation form simplifies follow-up transformations, such as
//! [conditional_ub_elimination][3]. It also simplifies the [rvsdg_to_scf][4] conversion.
//!
//! [0]: crate::rvsdg::SwitchNode
//! [1]: crate::rvsdg::transform::dead_value_elimination
//! [2]: https://doi.org/10.1145/269326
//! [3]: crate::rvsdg::transform::conditional_ub_elimination
//! [4]: crate::rvsdg_to_scf

use std::mem;

use rustc_hash::FxHashMap;

use crate::rvsdg::visit::region_nodes::RegionNodesVisitor;
use crate::rvsdg::{
    Connectivity, Node, NodeKind, Region, Rvsdg, SimpleNode, ValueInput, ValueOrigin, visit,
};
use crate::ty::{Int, TY_BOOL, TY_I32, TY_U32, Type};
use crate::{BranchCase, Module};

#[derive(Clone, Debug)]
enum ResolvedValue {
    Fallback,
    Bool(ValueInput),
    Case {
        encoding: Int,
        value: ValueInput,
        cases: Vec<BranchCase>,
    },
    Constant(u32),
    Index(ValueInput),
}

impl ResolvedValue {
    fn value_input(&self) -> Option<ValueInput> {
        match self {
            ResolvedValue::Fallback | ResolvedValue::Constant(_) => None,
            ResolvedValue::Bool(value) => Some(*value),
            ResolvedValue::Case { value, .. } => Some(*value),
            ResolvedValue::Index(value) => Some(*value),
        }
    }

    fn with_input(self, value: ValueInput) -> Self {
        match self {
            ResolvedValue::Fallback => ResolvedValue::Fallback,
            ResolvedValue::Bool(_) => ResolvedValue::Bool(value),
            ResolvedValue::Case {
                encoding, cases, ..
            } => ResolvedValue::Case {
                encoding,
                value,
                cases,
            },
            ResolvedValue::Constant(n) => ResolvedValue::Constant(n),
            ResolvedValue::Index(_) => ResolvedValue::Index(value),
        }
    }

    fn fold(self, other: ResolvedValue) -> ResolvedValue {
        // Note that the value-input does not actually matter here. We use this method to decide
        // the ResolvedValue kind for switch outputs and loop-values. For switch outputs, this will
        // result in the creation of a new switch output values, with which we later overwrite the
        // ResolvedValue's value-input using ResolvedValue::with_input. For loop-values, this will
        // result in a new loop-region argument and a new loop-output, for which we similarly
        // overwrite the ResolvedValue's value-input using ResolvedValue::with_input.

        match (self, other) {
            (ResolvedValue::Fallback, value) => value,
            (value, ResolvedValue::Fallback) => value,
            (ResolvedValue::Bool(a), ResolvedValue::Bool(_)) => ResolvedValue::Bool(a),
            (
                ResolvedValue::Case {
                    encoding: a_encoding,
                    value: a,
                    cases: a_cases,
                },
                ResolvedValue::Case {
                    encoding: b_encoding,
                    cases: b_cases,
                    ..
                },
            ) => {
                if a_encoding == b_encoding && a_cases == b_cases {
                    ResolvedValue::Case {
                        encoding: a_encoding,
                        value: a,
                        cases: a_cases,
                    }
                } else if is_identity_mapping(a_encoding, &a_cases)
                    && is_identity_mapping(b_encoding, &b_cases)
                {
                    ResolvedValue::Index(a)
                } else {
                    ResolvedValue::Fallback
                }
            }
            (ResolvedValue::Constant(a), ResolvedValue::Constant(b)) => {
                if a == b {
                    ResolvedValue::Constant(a)
                } else {
                    // Two different constants can be represented by a raw index value.
                    // We don't have a ValueInput yet, so we use a dummy one that will be
                    // overwritten later.
                    ResolvedValue::Index(ValueInput::output(TY_U32, slotmap::Key::null(), 0))
                }
            }
            (ResolvedValue::Constant(n), ResolvedValue::Bool(v))
            | (ResolvedValue::Bool(v), ResolvedValue::Constant(n)) => {
                if n <= 1 {
                    ResolvedValue::Bool(v)
                } else {
                    ResolvedValue::Fallback
                }
            }
            (
                ResolvedValue::Constant(_),
                ResolvedValue::Case {
                    encoding,
                    value,
                    cases,
                },
            )
            | (
                ResolvedValue::Case {
                    encoding,
                    value,
                    cases,
                },
                ResolvedValue::Constant(_),
            ) => {
                if is_identity_mapping(encoding, &cases) {
                    ResolvedValue::Index(value)
                } else {
                    ResolvedValue::Fallback
                }
            }
            (ResolvedValue::Index(a), ResolvedValue::Index(_)) => ResolvedValue::Index(a),
            (
                ResolvedValue::Index(v),
                ResolvedValue::Case {
                    encoding, cases, ..
                },
            )
            | (
                ResolvedValue::Case {
                    encoding, cases, ..
                },
                ResolvedValue::Index(v),
            ) => {
                if is_identity_mapping(encoding, &cases) {
                    ResolvedValue::Index(v)
                } else {
                    ResolvedValue::Fallback
                }
            }
            (ResolvedValue::Index(v), ResolvedValue::Constant(_))
            | (ResolvedValue::Constant(_), ResolvedValue::Index(v)) => ResolvedValue::Index(v),
            _ => ResolvedValue::Fallback,
        }
    }
}

fn is_identity_mapping(encoding: Int, cases: &[BranchCase]) -> bool {
    for (i, &case) in cases.iter().enumerate() {
        let value = if encoding.signed {
            case.decode_i32(encoding.size).map(i128::from)
        } else {
            case.decode_u32(encoding.size).map(i128::from)
        };

        if value != Ok(i as i128) {
            return false;
        }
    }

    true
}

fn convert_value(rvsdg: &mut Rvsdg, region: Region, value: ValueInput, ty: Type) -> ValueInput {
    if value.ty == ty {
        return value;
    }

    // Case values may be discriminants. Convert them explicitly when routing through backend
    // integer values, or through unsigned indices after folding an identity mapping.
    let node = match ty {
        TY_I32 => rvsdg.add_op_convert_to_i32(region, value),
        TY_U32 => rvsdg.add_op_convert_to_u32(region, value),
        _ => unreachable!(),
    };

    ValueInput::output(ty, node, 0)
}

pub struct BranchSelectorNormalizer {
    cache: FxHashMap<(Region, ValueOrigin), ResolvedValue>,
    collector: SwitchCollector,
}

impl BranchSelectorNormalizer {
    pub fn new() -> Self {
        Self {
            cache: FxHashMap::default(),
            collector: SwitchCollector::new(),
        }
    }

    pub fn transform_region(&mut self, rvsdg: &mut Rvsdg, region: Region) {
        self.collector.collect(rvsdg, region);

        let mut switches = mem::replace(&mut self.collector.switches, Vec::new());

        for switch in switches.drain(..) {
            self.normalize_switch_branch_selector(rvsdg, switch);
        }

        // Place the switches Vec back in the collector so that its allocation can be reused for
        // the next region.
        mem::swap(&mut self.collector.switches, &mut switches);
    }

    fn resolve_value(
        &mut self,
        rvsdg: &mut Rvsdg,
        region: Region,
        origin: ValueOrigin,
    ) -> ResolvedValue {
        if let Some(resolved) = self.cache.get(&(region, origin)) {
            return resolved.clone();
        }

        let resolved = self.route_value(rvsdg, region, origin);

        self.cache.insert((region, origin), resolved.clone());

        resolved
    }

    fn route_value(
        &mut self,
        rvsdg: &mut Rvsdg,
        region: Region,
        origin: ValueOrigin,
    ) -> ResolvedValue {
        match origin {
            ValueOrigin::Output { producer, output } => {
                self.route_node_output(rvsdg, producer, output)
            }
            ValueOrigin::Argument(arg) => self.route_argument(rvsdg, region, arg),
        }
    }

    fn route_node_output(&mut self, rvsdg: &mut Rvsdg, node: Node, output: u32) -> ResolvedValue {
        match rvsdg[node].kind() {
            NodeKind::Simple(SimpleNode::OpBoolToBranchSelector(_)) => {
                self.route_op_bool_to_branch_selector_output(rvsdg, node)
            }
            NodeKind::Simple(SimpleNode::OpCaseToBranchSelector(_)) => {
                self.route_op_case_to_branch_selector_output(rvsdg, node)
            }
            NodeKind::Simple(SimpleNode::ConstPredicate(_)) => {
                let value = rvsdg[node].expect_const_predicate().value();

                ResolvedValue::Constant(value)
            }
            NodeKind::Simple(SimpleNode::ConstFallback(_)) => ResolvedValue::Fallback,
            NodeKind::Switch(_) => self.route_switch_output(rvsdg, node, output),
            NodeKind::Loop(_) => self.route_loop_output(rvsdg, node, output),
            kind => panic!(
                "predicate origin is not a normalization node, switch, or loop: node={:?}, \
                kind={:?}",
                node, kind
            ),
        }
    }

    fn route_op_bool_to_branch_selector_output(
        &self,
        rvsdg: &mut Rvsdg,
        node: Node,
    ) -> ResolvedValue {
        ResolvedValue::Bool(rvsdg[node].value_inputs()[0])
    }

    fn route_op_case_to_branch_selector_output(
        &self,
        rvsdg: &mut Rvsdg,
        node: Node,
    ) -> ResolvedValue {
        let op = rvsdg[node].expect_op_case_to_branch_selector();

        ResolvedValue::Case {
            encoding: op.encoding(),
            value: rvsdg[node].value_inputs()[0],
            cases: op.cases().to_vec(),
        }
    }

    fn route_switch_output(&mut self, rvsdg: &mut Rvsdg, node: Node, output: u32) -> ResolvedValue {
        let branch_count = rvsdg[node].expect_switch().branches().len();
        let mut resolved_values = Vec::with_capacity(branch_count);
        let mut folded_value = ResolvedValue::Fallback;

        for i in 0..branch_count {
            let branch_region = rvsdg[node].expect_switch().branches()[i];
            let branch_origin = rvsdg[branch_region].value_results()[output as usize].origin;
            let resolved = self.resolve_value(rvsdg, branch_region, branch_origin);

            resolved_values.push(resolved.clone());
            folded_value = folded_value.fold(resolved);
        }

        let value_ty = match folded_value {
            ResolvedValue::Bool(_) => TY_BOOL,
            ResolvedValue::Case { encoding, .. } => encoding.backend_ty(),
            ResolvedValue::Constant(_) | ResolvedValue::Index(_) => TY_U32,
            ResolvedValue::Fallback => {
                panic!("folded value must resolve to something other than a fallback value")
            }
        };

        let new_output = rvsdg.add_switch_output(node, value_ty);

        for i in 0..branch_count {
            let branch_region = rvsdg[node].expect_switch().branches()[i];

            let origin = match &resolved_values[i] {
                ResolvedValue::Fallback => {
                    // Apparently, the original predicate result for this branch connects to a fallback
                    // node. We assume the value will never actually be used and may provide any value
                    // as a valid value.

                    let node = match value_ty {
                        TY_BOOL => rvsdg.add_const_bool(branch_region, false),
                        TY_I32 => rvsdg.add_const_i32(branch_region, 0),
                        TY_U32 => rvsdg.add_const_u32(branch_region, 0),
                        _ => unreachable!(),
                    };

                    ValueOrigin::Output {
                        producer: node,
                        output: 0,
                    }
                }
                ResolvedValue::Bool(v)
                | ResolvedValue::Case { value: v, .. }
                | ResolvedValue::Index(v) => {
                    convert_value(rvsdg, branch_region, *v, value_ty).origin
                }
                ResolvedValue::Constant(n) => {
                    let node = if value_ty == TY_BOOL {
                        // Constant(0) maps to true, Constant(1) maps to false for Bool results.
                        // This matches how OpBoolToBranchSelector works (true -> 0, false -> 1).
                        rvsdg.add_const_bool(branch_region, *n == 0)
                    } else {
                        rvsdg.add_const_u32(branch_region, *n)
                    };

                    ValueOrigin::Output {
                        producer: node,
                        output: 0,
                    }
                }
            };

            rvsdg.reconnect_region_result(branch_region, new_output, origin);
        }

        folded_value.with_input(ValueInput::output(value_ty, node, new_output))
    }

    fn route_loop_output(&mut self, rvsdg: &mut Rvsdg, node: Node, output: u32) -> ResolvedValue {
        let loop_node = rvsdg[node].expect_loop();
        let loop_region = loop_node.loop_region();

        self.route_loop_value(rvsdg, loop_region, node, output);

        let outer_region = rvsdg[node].region();
        let output_origin = ValueOrigin::Output {
            producer: node,
            output,
        };

        self.cache
            .get(&(outer_region, output_origin))
            .expect("value should be cached by route_loop_value")
            .clone()
    }

    fn route_argument(&mut self, rvsdg: &mut Rvsdg, region: Region, arg: u32) -> ResolvedValue {
        let owner = rvsdg[region].owner();

        match rvsdg[owner].kind() {
            NodeKind::Switch(_) => self.route_switch_argument(rvsdg, owner, arg),
            NodeKind::Loop(_) => self.route_loop_argument(rvsdg, region, owner, arg),
            kind => panic!(
                "predicate origin is a region argument but owner is not a switch or loop: \
                owner={:?}, arg={}, kind={:?}",
                owner, arg, kind
            ),
        }
    }

    fn route_switch_argument(&mut self, rvsdg: &mut Rvsdg, node: Node, arg: u32) -> ResolvedValue {
        let outer_region = rvsdg[node].region();
        let input = arg + 1;
        let input_origin = rvsdg[node].value_inputs()[input as usize].origin;
        let resolved_value = self.resolve_value(rvsdg, outer_region, input_origin);

        let branch_resolved_value = if let Some(value_input) = resolved_value.value_input() {
            let new_input = rvsdg.add_switch_input(node, value_input);
            let new_arg = new_input - 1;

            resolved_value.with_input(ValueInput::argument(value_input.ty, new_arg))
        } else {
            resolved_value
        };

        let branch_count = rvsdg[node].expect_switch().branches().len();
        let predicate_arg = ValueOrigin::Argument(arg);

        for i in 0..branch_count {
            let branch_region = rvsdg[node].expect_switch().branches()[i];
            self.cache.insert(
                (branch_region, predicate_arg),
                branch_resolved_value.clone(),
            );
        }

        branch_resolved_value
    }

    fn route_loop_argument(
        &mut self,
        rvsdg: &mut Rvsdg,
        loop_region: Region,
        node: Node,
        arg: u32,
    ) -> ResolvedValue {
        self.route_loop_value(rvsdg, loop_region, node, arg);

        let arg = ValueOrigin::Argument(arg);

        self.cache
            .get(&(loop_region, arg))
            .expect("value should be cached by route_loop_value")
            .clone()
    }

    fn route_loop_value(
        &mut self,
        rvsdg: &mut Rvsdg,
        loop_region: Region,
        node: Node,
        loop_value_index: u32,
    ) {
        let outer_region = rvsdg[node].region();
        let result_index = loop_value_index + 1;

        let input_origin = rvsdg[node].value_inputs()[loop_value_index as usize].origin;
        let result_origin = rvsdg[loop_region].value_results()[result_index as usize].origin;

        let input_resolved = self.resolve_value(rvsdg, outer_region, input_origin);

        let ty = match &input_resolved {
            ResolvedValue::Fallback => {
                // If the loop-input resolves to a fallback predicate, then we can assume that it
                // was the loop-output that triggered the normalization, as the loop-input should
                // be userless. We'll resolve the value for the loop-result origin to determine the
                // type for the new loop value.
                //
                // Note that we assert explicitly that the loop-argument is unused, since when for
                // whatever reason the loop-result would resolve to this loop-argument, we would
                // trigger a recursion loop resulting in a stack-overflow.
                assert!(
                    rvsdg[loop_region].value_arguments()[loop_value_index as usize]
                        .users
                        .is_empty()
                );

                // Note that we end op resolving the same origin again below, but since
                // `resolve_value` caches its results, this is not as expensive as it might seem.
                match self.resolve_value(rvsdg, loop_region, result_origin) {
                    ResolvedValue::Bool(_) => TY_BOOL,
                    ResolvedValue::Case { encoding, .. } => encoding.backend_ty(),
                    ResolvedValue::Constant(_) | ResolvedValue::Index(_) => TY_U32,
                    ResolvedValue::Fallback => {
                        panic!("a loop result should not resolve to a fallback predicate");
                    }
                }
            }
            ResolvedValue::Bool(_) => TY_BOOL,
            ResolvedValue::Case { encoding, .. } => encoding.backend_ty(),
            ResolvedValue::Constant(_) | ResolvedValue::Index(_) => TY_U32,
        };

        // Add the new loop-value.
        let value_input = match &input_resolved {
            ResolvedValue::Fallback => {
                let node = rvsdg.add_const_fallback(outer_region, ty);
                ValueInput::output(ty, node, 0)
            }
            ResolvedValue::Bool(v)
            | ResolvedValue::Case { value: v, .. }
            | ResolvedValue::Index(v) => convert_value(rvsdg, outer_region, *v, ty),
            ResolvedValue::Constant(n) => {
                let node = if ty == TY_BOOL {
                    rvsdg.add_const_bool(outer_region, *n == 0)
                } else {
                    rvsdg.add_const_u32(outer_region, *n)
                };
                ValueInput::output(ty, node, 0)
            }
        };
        let new_index = rvsdg.add_loop_input(node, value_input);

        // Register the mapping from the original predicate argument to the new loop-argument that
        // we've just added. Make sure we do this before we try to resolve the loop-result's origin,
        // as the loop-result's origin may resolve to the loop-argument, and if we haven't already
        // registered an entry for it, this would lead to a recursion loop and a stack-overflow.
        let predicate_arg = ValueOrigin::Argument(loop_value_index);
        let arg_value = input_resolved
            .clone()
            .with_input(ValueInput::argument(ty, new_index));
        self.cache.insert((loop_region, predicate_arg), arg_value);

        // Now we can safely resolve the loop-result's value.
        let result_resolved = self.resolve_value(rvsdg, loop_region, result_origin);

        // Replace the initial placeholder input that the new loop-result was created with, with the
        // value we just resolved.
        let result_input = match &result_resolved {
            ResolvedValue::Fallback => {
                panic!("a loop result should not resolve to a fallback predicate");
            }
            ResolvedValue::Bool(v)
            | ResolvedValue::Case { value: v, .. }
            | ResolvedValue::Index(v) => convert_value(rvsdg, loop_region, *v, ty),
            ResolvedValue::Constant(n) => {
                let node = if ty == TY_BOOL {
                    rvsdg.add_const_bool(loop_region, *n == 0)
                } else {
                    rvsdg.add_const_u32(loop_region, *n)
                };
                ValueInput::output(ty, node, 0)
            }
        };
        rvsdg.reconnect_region_result(loop_region, new_index + 1, result_input.origin);

        // Register the mapping from the original predicate output to the new loop-output that
        // we've just added.
        let predicate_output = ValueOrigin::Output {
            producer: node,
            output: loop_value_index,
        };
        let output_value =
            result_resolved
                .clone()
                .with_input(ValueInput::output(value_input.ty, node, new_index));
        self.cache
            .insert((outer_region, predicate_output), output_value);

        // Final check to ensure that the values we resolved for the loop-input and the loop-result
        // are compatible.
        if matches!(
            input_resolved.fold(result_resolved),
            ResolvedValue::Fallback
        ) {
            panic!("incompatible branch selector kinds at loop");
        }
    }

    fn normalize_switch_branch_selector(&mut self, rvsdg: &mut Rvsdg, switch_node: Node) {
        let region = rvsdg[switch_node].region();
        let branch_selector_input = rvsdg[switch_node].expect_switch().branch_selector();
        let origin = branch_selector_input.origin;

        let needs_normalization = match origin {
            ValueOrigin::Output { producer, output } => {
                let is_normalization_node = rvsdg[producer].is_op_bool_to_branch_selector()
                    || rvsdg[producer].is_op_case_to_branch_selector();

                if !is_normalization_node {
                    true
                } else {
                    rvsdg[producer].value_outputs()[output as usize].users.len() > 1
                }
            }
            ValueOrigin::Argument(_) => true,
        };

        if needs_normalization {
            let resolved = self.resolve_value(rvsdg, region, origin);
            let branch_count = u32::try_from(rvsdg[switch_node].expect_switch().branches().len())
                .expect("switch branch count must fit a u32");

            let normalization_node = match resolved {
                ResolvedValue::Bool(value) => rvsdg.add_op_bool_to_branch_selector(region, value),
                ResolvedValue::Case {
                    encoding,
                    value,
                    cases,
                } => rvsdg.add_op_case_to_branch_selector(region, value, encoding, cases),
                ResolvedValue::Constant(n) => {
                    if branch_count == 2 {
                        let value = rvsdg.add_const_bool(region, n == 0);
                        rvsdg.add_op_bool_to_branch_selector(
                            region,
                            ValueInput::output(TY_BOOL, value, 0),
                        )
                    } else {
                        let value = rvsdg.add_const_u32(region, n);
                        let cases: Vec<_> = (0..branch_count - 1).map(BranchCase::from).collect();

                        rvsdg.add_op_case_to_branch_selector(
                            region,
                            ValueInput::output(TY_U32, value, 0),
                            Int::U32,
                            cases,
                        )
                    }
                }
                ResolvedValue::Index(value) => {
                    let cases: Vec<_> = (0..branch_count - 1).map(BranchCase::from).collect();

                    rvsdg.add_op_case_to_branch_selector(region, value, Int::U32, cases)
                }
                ResolvedValue::Fallback => panic!("cannot normalize a fallback value"),
            };

            let output_origin = ValueOrigin::Output {
                producer: normalization_node,
                output: 0,
            };

            rvsdg.reconnect_value_input(switch_node, 0, output_origin);
        }
    }
}

struct SwitchCollector {
    switches: Vec<Node>,
}

impl SwitchCollector {
    fn new() -> Self {
        Self {
            switches: Vec::new(),
        }
    }

    fn collect(&mut self, rvsdg: &Rvsdg, region: Region) {
        self.switches.clear();

        self.visit_region(rvsdg, region);
    }
}

impl RegionNodesVisitor for SwitchCollector {
    fn visit_node(&mut self, rvsdg: &Rvsdg, node: Node) {
        if rvsdg[node].is_switch() {
            self.switches.push(node);
        }

        visit::region_nodes::visit_node(self, rvsdg, node);
    }
}

pub fn transform_entry_points(module: &Module, rvsdg: &mut Rvsdg) {
    let mut normalizer = BranchSelectorNormalizer::new();

    for (entry_point, _) in module.entry_points.iter() {
        let fn_node = rvsdg
            .get_function_node(entry_point)
            .expect("function not registered");
        let body_region = rvsdg[fn_node].expect_function().body_region();

        normalizer.transform_region(rvsdg, body_region);
    }
}

#[cfg(test)]
mod tests {
    use std::iter;

    use super::*;
    use crate::rvsdg::{ValueOrigin, ValueOutput};
    use crate::ty::{IntSize, TY_BOOL, TY_DUMMY, TY_I32, TY_PREDICATE};
    use crate::{FnSig, Function, Symbol};

    #[test]
    fn identity_mapping_uses_case_encoding() {
        let cases: Vec<_> = (0u8..=128).map(BranchCase::from).collect();

        assert!(is_identity_mapping(
            Int {
                size: IntSize::I8,
                signed: false
            },
            &cases
        ));
        assert!(!is_identity_mapping(
            Int {
                size: IntSize::I8,
                signed: true
            },
            &cases
        ));
        assert!(is_identity_mapping(Int::I32, &cases));
    }

    #[test]
    fn test_normalize_switch_branch_selector() {
        let mut module = Module::new(Symbol::from_ref("test"));
        let mut rvsdg = Rvsdg::new(module.ty.clone());

        let function = Function {
            name: Symbol::from_ref("f"),
            module: Symbol::from_ref("test"),
        };

        module.fn_sigs.register(
            function,
            FnSig {
                name: function.name,
                ty: TY_DUMMY,
                args: vec![],
                ret_ty: None,
            },
        );

        let (_, region) = rvsdg.register_function(&module, function, iter::empty());

        let bool_value = rvsdg.add_const_bool(region, true);
        let bool_to_pred = rvsdg
            .add_op_bool_to_branch_selector(region, ValueInput::output(TY_BOOL, bool_value, 0));

        let switch_node = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, bool_to_pred, 0)],
            vec![],
            None,
        );
        rvsdg.add_switch_branch(switch_node);
        rvsdg.add_switch_branch(switch_node);

        // Add another user to the predicate to trigger normalization
        let another_switch = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, bool_to_pred, 0)],
            vec![],
            None,
        );
        rvsdg.add_switch_branch(another_switch);
        rvsdg.add_switch_branch(another_switch);

        // Verify that bool_to_pred has 2 users
        assert_eq!(rvsdg[bool_to_pred].value_outputs()[0].users.len(), 2);

        let mut normalizer = BranchSelectorNormalizer::new();

        normalizer.transform_region(&mut rvsdg, region);

        let branch_selector = rvsdg[switch_node].expect_switch().branch_selector();

        let ValueOrigin::Output {
            producer: switch_branch_selector,
            output: 0,
        } = branch_selector.origin
        else {
            panic!("expected output origin");
        };

        assert_ne!(switch_branch_selector, bool_to_pred);

        let switch_branch_selector =
            rvsdg[switch_branch_selector].expect_op_bool_to_branch_selector();

        assert_eq!(switch_branch_selector.value_outputs()[0].users.len(), 1);

        // Verify that the new branch selector uses the correct input value
        let ValueOrigin::Output {
            producer: switch_branch_selector_input_producer,
            output: 0,
        } = switch_branch_selector.value_inputs()[0].origin
        else {
            panic!("expected output origin for new branch selector input");
        };
        assert_eq!(switch_branch_selector_input_producer, bool_value);

        let branch_selector_2 = rvsdg[another_switch].expect_switch().branch_selector();

        let ValueOrigin::Output {
            producer: another_switch_branch_selector,
            output: 0,
        } = branch_selector_2.origin
        else {
            panic!("expected output origin");
        };

        // `another_switch` still uses `bool_to_pred` as it became the sole user after the other
        // switch was normalized.
        assert_eq!(another_switch_branch_selector, bool_to_pred);
        assert_eq!(
            rvsdg[another_switch_branch_selector].value_outputs()[0]
                .users
                .len(),
            1
        );
    }

    #[test]
    fn test_normalize_switch_const_predicate() {
        let mut module = Module::new(Symbol::from_ref("test"));
        let mut rvsdg = Rvsdg::new(module.ty.clone());

        let function = Function {
            name: Symbol::from_ref("f"),
            module: Symbol::from_ref("test"),
        };

        module.fn_sigs.register(
            function,
            FnSig {
                name: function.name,
                ty: TY_DUMMY,
                args: vec![],
                ret_ty: None,
            },
        );

        let (_, region) = rvsdg.register_function(&module, function, iter::empty());

        let const_pred = rvsdg.add_const_predicate(region, 0);

        let switch_node = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, const_pred, 0)],
            vec![],
            None,
        );
        rvsdg.add_switch_branch(switch_node);
        rvsdg.add_switch_branch(switch_node);

        let mut normalizer = BranchSelectorNormalizer::new();
        normalizer.transform_region(&mut rvsdg, region);

        let branch_selector = rvsdg[switch_node].expect_switch().branch_selector();
        let ValueOrigin::Output {
            producer,
            output: 0,
        } = branch_selector.origin
        else {
            panic!("expected output origin");
        };

        // It should be normalized to OpBoolToBranchSelector because it has 2 branches
        assert!(rvsdg[producer].is_op_bool_to_branch_selector());

        let bool_input = rvsdg[producer].value_inputs()[0];
        let ValueOrigin::Output {
            producer: bool_producer,
            output: 0,
        } = bool_input.origin
        else {
            panic!("expected output origin for bool input");
        };

        // The bool input should be a ConstBool(true) because n=0
        assert_eq!(rvsdg[bool_producer].expect_const_bool().value(), true);
    }

    #[test]
    fn test_normalize_switch_routing_through_switch() {
        let mut module = Module::new(Symbol::from_ref("test"));
        let mut rvsdg = Rvsdg::new(module.ty.clone());

        let function = Function {
            name: Symbol::from_ref("f"),
            module: Symbol::from_ref("test"),
        };

        module.fn_sigs.register(
            function,
            FnSig {
                name: function.name,
                ty: TY_DUMMY,
                args: vec![],
                ret_ty: None,
            },
        );

        let (_, region) = rvsdg.register_function(&module, function, iter::empty());

        let bool_value = rvsdg.add_const_bool(region, true);
        let bool_to_pred = rvsdg
            .add_op_bool_to_branch_selector(region, ValueInput::output(TY_BOOL, bool_value, 0));

        // Switch_0 that returns the predicate
        let switch_0 = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, bool_to_pred, 0)],
            vec![ValueOutput::new(TY_PREDICATE)],
            None,
        );

        // Pass the predicate as an additional argument to switch_0
        rvsdg.add_switch_input(switch_0, ValueInput::output(TY_PREDICATE, bool_to_pred, 0));

        let switch_0_branch_0 = rvsdg.add_switch_branch(switch_0);
        rvsdg.reconnect_region_result(switch_0_branch_0, 0, ValueOrigin::Argument(0));

        let switch_0_branch_1 = rvsdg.add_switch_branch(switch_0);
        rvsdg.reconnect_region_result(switch_0_branch_1, 0, ValueOrigin::Argument(0));

        // Another switch that uses the predicate returned by switch_0
        let switch_1 = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, switch_0, 0)],
            vec![],
            None,
        );
        rvsdg.add_switch_branch(switch_1);
        rvsdg.add_switch_branch(switch_1);

        let mut normalizer = BranchSelectorNormalizer::new();

        normalizer.transform_region(&mut rvsdg, region);

        let branch_selector = rvsdg[switch_1].expect_switch().branch_selector();

        let ValueOrigin::Output {
            producer: switch_1_branch_selector,
            output: 0,
        } = branch_selector.origin
        else {
            panic!("expected output origin");
        };

        assert!(rvsdg[switch_1_branch_selector].is_op_bool_to_branch_selector());

        // The input to this to-branch-selector node should be a new output of switch_0
        let ValueOrigin::Output {
            producer: switch_1_branch_selector_prod,
            output: 1,
        } = rvsdg[switch_1_branch_selector].value_inputs()[0].origin
        else {
            panic!("expected node output");
        };
        assert_eq!(switch_1_branch_selector_prod, switch_0);

        // Check that the new output of switch_0 has type BOOL
        assert_eq!(rvsdg[switch_0].value_outputs()[1].ty, TY_BOOL);

        // Verify that the new results of switch_0 are connected to the correct argument origin
        let b0_result_origin = rvsdg[switch_0_branch_0].value_results()[1].origin;
        assert_eq!(b0_result_origin, ValueOrigin::Argument(1));
        let b1_result_origin = rvsdg[switch_0_branch_1].value_results()[1].origin;
        assert_eq!(b1_result_origin, ValueOrigin::Argument(1));

        // Verify that the new input of switch_0 is connected to the bool_value
        let ValueOrigin::Output {
            producer: switch_0_new_input_producer,
            output: 0,
        } = rvsdg[switch_0].value_inputs()[2].origin
        else {
            panic!("expected output origin for switch_0 new input");
        };
        assert_eq!(switch_0_new_input_producer, bool_value);
    }

    #[test]
    fn test_normalize_switch_routing_through_loop() {
        let mut module = Module::new(Symbol::from_ref("test"));
        let mut rvsdg = Rvsdg::new(module.ty.clone());

        let function = Function {
            name: Symbol::from_ref("test_func"),
            module: Symbol::from_ref("test"),
        };

        module.fn_sigs.register(
            function,
            FnSig {
                name: function.name,
                ty: TY_DUMMY,
                args: vec![],
                ret_ty: None,
            },
        );

        let (_, region) = rvsdg.register_function(&module, function, iter::empty());

        // bool_value = true
        let bool_value = rvsdg.add_const_bool(region, true);

        // bool_to_pred = OpBoolToBranchSelector(bool_value)
        let bool_to_pred = rvsdg
            .add_op_bool_to_branch_selector(region, ValueInput::output(TY_BOOL, bool_value, 0));

        // loop_node: passes predicate through
        let (loop_node, loop_region) = rvsdg.add_loop(
            region,
            vec![ValueInput::output(TY_PREDICATE, bool_to_pred, 0)],
            None,
        );

        // Reentry condition: always false (run once)
        let false_const = rvsdg.add_const_bool(loop_region, false);
        rvsdg.reconnect_region_result(
            loop_region,
            0,
            ValueOrigin::Output {
                producer: false_const,
                output: 0,
            },
        );

        // Loop result: return the predicate argument
        rvsdg.reconnect_region_result(loop_region, 1, ValueOrigin::Argument(0));

        // Switch that uses the predicate returned by loop_node
        let switch_node = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, loop_node, 0)],
            vec![],
            None,
        );
        rvsdg.add_switch_branch(switch_node);
        rvsdg.add_switch_branch(switch_node);

        let mut normalizer = BranchSelectorNormalizer::new();
        normalizer.transform_region(&mut rvsdg, region);

        let branch_selector = rvsdg[switch_node].expect_switch().branch_selector();

        let ValueOrigin::Output {
            producer: switch_branch_selector,
            output: 0,
        } = branch_selector.origin
        else {
            panic!("expected output origin for switch branch selector");
        };

        assert!(rvsdg[switch_branch_selector].is_op_bool_to_branch_selector());

        // The input to this to-branch-selector node should be a new output of loop_node
        let origin = rvsdg[switch_branch_selector].value_inputs()[0].origin;
        let ValueOrigin::Output {
            producer: loop_node_prod,
            output: loop_output_index,
        } = origin
        else {
            panic!("expected loop output origin");
        };
        assert_eq!(loop_node_prod, loop_node);
        assert_eq!(loop_output_index, 1);

        // Check that the new output of loop_node has type BOOL
        assert_eq!(rvsdg[loop_node].value_outputs()[1].ty, TY_BOOL);

        // Verify that the new loop region result is connected to the new loop region argument
        let loop_new_result_origin = rvsdg[loop_region].value_results()[2].origin;
        assert_eq!(loop_new_result_origin, ValueOrigin::Argument(1));

        // Verify that the new input of loop_node is connected to the bool_value
        let ValueOrigin::Output {
            producer: loop_new_input_producer,
            output: 0,
        } = rvsdg[loop_node].value_inputs()[1].origin
        else {
            panic!("expected output origin for loop new input");
        };
        assert_eq!(loop_new_input_producer, bool_value);
    }

    #[test]
    fn test_normalize_mixed_folding_bool_const() {
        let mut module = Module::new(Symbol::from_ref("test"));
        let mut rvsdg = Rvsdg::new(module.ty.clone());
        let function = Function {
            name: Symbol::from_ref("f"),
            module: Symbol::from_ref("test"),
        };

        module.fn_sigs.register(
            function,
            FnSig {
                name: function.name,
                ty: TY_DUMMY,
                args: vec![],
                ret_ty: None,
            },
        );

        let (_, region) = rvsdg.register_function(&module, function, iter::empty());

        let bool_val = rvsdg.add_const_bool(region, true);
        let bool_pred =
            rvsdg.add_op_bool_to_branch_selector(region, ValueInput::output(TY_BOOL, bool_val, 0));

        // Rename switch_inner/outer to switch_0/1 as they are not nested.
        let switch_0 = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, bool_pred, 0)],
            vec![ValueOutput::new(TY_PREDICATE)],
            None,
        );
        let b0 = rvsdg.add_switch_branch(switch_0);
        let c0 = rvsdg.add_const_predicate(b0, 0);
        rvsdg.reconnect_region_result(
            b0,
            0,
            ValueOrigin::Output {
                producer: c0,
                output: 0,
            },
        );

        let b1 = rvsdg.add_switch_branch(switch_0);
        let b1_val = rvsdg.add_const_bool(b1, false);
        let b1_pred =
            rvsdg.add_op_bool_to_branch_selector(b1, ValueInput::output(TY_BOOL, b1_val, 0));
        rvsdg.reconnect_region_result(
            b1,
            0,
            ValueOrigin::Output {
                producer: b1_pred,
                output: 0,
            },
        );

        let switch_1 = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, switch_0, 0)],
            vec![],
            None,
        );
        rvsdg.add_switch_branch(switch_1);
        rvsdg.add_switch_branch(switch_1);

        let mut normalizer = BranchSelectorNormalizer::new();
        normalizer.transform_region(&mut rvsdg, region);

        let branch_selector = rvsdg[switch_1].expect_switch().branch_selector();
        let ValueOrigin::Output {
            producer,
            output: 0,
        } = branch_selector.origin
        else {
            panic!("expected output origin");
        };

        assert!(rvsdg[producer].is_op_bool_to_branch_selector());
        let input = rvsdg[producer].value_inputs()[0];
        assert_eq!(input.ty, TY_BOOL);
        let ValueOrigin::Output {
            producer,
            output: 1,
        } = input.origin
        else {
            panic!("expected output origin");
        };
        assert_eq!(producer, switch_0);

        let b0_new_result = rvsdg[b0].value_results()[1].origin;
        let ValueOrigin::Output {
            producer: b0_new_producer,
            ..
        } = b0_new_result
        else {
            panic!("expected output origin in b0");
        };
        assert!(rvsdg[b0_new_producer].is_const_bool());
        assert_eq!(rvsdg[b0_new_producer].expect_const_bool().value(), true);

        let b1_new_result = rvsdg[b1].value_results()[1].origin;
        assert_eq!(
            b1_new_result,
            ValueOrigin::Output {
                producer: b1_val,
                output: 0
            }
        );
    }

    #[test]
    fn test_normalize_mixed_folding_const_const() {
        let mut module = Module::new(Symbol::from_ref("test"));
        let mut rvsdg = Rvsdg::new(module.ty.clone());
        let function = Function {
            name: Symbol::from_ref("f"),
            module: Symbol::from_ref("test"),
        };

        module.fn_sigs.register(
            function,
            FnSig {
                name: function.name,
                ty: TY_DUMMY,
                args: vec![],
                ret_ty: None,
            },
        );

        let (_, region) = rvsdg.register_function(&module, function, iter::empty());

        let bool_val = rvsdg.add_const_bool(region, true);
        let bool_pred =
            rvsdg.add_op_bool_to_branch_selector(region, ValueInput::output(TY_BOOL, bool_val, 0));

        let switch_0 = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, bool_pred, 0)],
            vec![ValueOutput::new(TY_PREDICATE)],
            None,
        );
        let b0 = rvsdg.add_switch_branch(switch_0);
        let c0 = rvsdg.add_const_predicate(b0, 0);
        rvsdg.reconnect_region_result(
            b0,
            0,
            ValueOrigin::Output {
                producer: c0,
                output: 0,
            },
        );

        let b1 = rvsdg.add_switch_branch(switch_0);
        let c1 = rvsdg.add_const_predicate(b1, 1);
        rvsdg.reconnect_region_result(
            b1,
            0,
            ValueOrigin::Output {
                producer: c1,
                output: 0,
            },
        );

        let switch_1 = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, switch_0, 0)],
            vec![],
            None,
        );
        rvsdg.add_switch_branch(switch_1);
        rvsdg.add_switch_branch(switch_1);
        rvsdg.add_switch_branch(switch_1);

        let mut normalizer = BranchSelectorNormalizer::new();
        normalizer.transform_region(&mut rvsdg, region);

        let branch_selector = rvsdg[switch_1].expect_switch().branch_selector();
        let ValueOrigin::Output {
            producer,
            output: 0,
        } = branch_selector.origin
        else {
            panic!("expected output origin");
        };

        // Folded value should be Index (because 0 != 1)
        assert!(rvsdg[producer].is_op_case_to_branch_selector());
        let input = rvsdg[producer].value_inputs()[0];
        assert_eq!(input.ty, TY_U32);
        let ValueOrigin::Output {
            producer: input_producer,
            output: 1,
        } = input.origin
        else {
            panic!("expected output origin");
        };
        assert_eq!(input_producer, switch_0);

        let b0_new_result = rvsdg[b0].value_results()[1].origin;
        let ValueOrigin::Output {
            producer: b0_new_producer,
            output: 0,
        } = b0_new_result
        else {
            panic!("expected output origin in b0");
        };
        assert!(rvsdg[b0_new_producer].is_const_u32());
        assert_eq!(rvsdg[b0_new_producer].expect_const_u32().value(), 0);

        let b1_new_result = rvsdg[b1].value_results()[1].origin;
        let ValueOrigin::Output {
            producer: b1_new_producer,
            output: 0,
        } = b1_new_result
        else {
            panic!("expected output origin in b1");
        };
        assert!(rvsdg[b1_new_producer].is_const_u32());
        assert_eq!(rvsdg[b1_new_producer].expect_const_u32().value(), 1);
    }

    #[test]
    fn test_normalize_mixed_folding_case_const() {
        let mut module = Module::new(Symbol::from_ref("test"));
        let mut rvsdg = Rvsdg::new(module.ty.clone());
        let function = Function {
            name: Symbol::from_ref("f"),
            module: Symbol::from_ref("test"),
        };

        module.fn_sigs.register(
            function,
            FnSig {
                name: function.name,
                ty: TY_DUMMY,
                args: vec![],
                ret_ty: None,
            },
        );

        let (_, region) = rvsdg.register_function(&module, function, iter::empty());

        let bool_val = rvsdg.add_const_bool(region, true);
        let bool_pred =
            rvsdg.add_op_bool_to_branch_selector(region, ValueInput::output(TY_BOOL, bool_val, 0));

        let switch_0 = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, bool_pred, 0)],
            vec![ValueOutput::new(TY_PREDICATE)],
            None,
        );
        let b0 = rvsdg.add_switch_branch(switch_0);
        let c0 = rvsdg.add_const_predicate(b0, 0);
        rvsdg.reconnect_region_result(
            b0,
            0,
            ValueOrigin::Output {
                producer: c0,
                output: 0,
            },
        );

        let b1 = rvsdg.add_switch_branch(switch_0);
        let b1_val = rvsdg.add_const_u32(b1, 5);
        let b1_pred = rvsdg.add_op_case_to_branch_selector(
            b1,
            ValueInput::output(TY_U32, b1_val, 0),
            Int::U32,
            vec![BranchCase::from(0u32)],
        );
        rvsdg.reconnect_region_result(
            b1,
            0,
            ValueOrigin::Output {
                producer: b1_pred,
                output: 0,
            },
        );

        let switch_1 = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, switch_0, 0)],
            vec![],
            None,
        );
        rvsdg.add_switch_branch(switch_1);
        rvsdg.add_switch_branch(switch_1);

        let mut normalizer = BranchSelectorNormalizer::new();
        normalizer.transform_region(&mut rvsdg, region);

        let branch_selector = rvsdg[switch_1].expect_switch().branch_selector();
        let ValueOrigin::Output {
            producer,
            output: 0,
        } = branch_selector.origin
        else {
            panic!("expected output origin");
        };

        // Folded value should be Index
        assert!(rvsdg[producer].is_op_case_to_branch_selector());
        let cases = rvsdg[producer].expect_op_case_to_branch_selector().cases();
        assert_eq!(cases, &[BranchCase::from(0u32)]);
        let input = rvsdg[producer].value_inputs()[0];
        assert_eq!(input.ty, TY_U32);
        let ValueOrigin::Output {
            producer: input_producer,
            output: 1,
        } = input.origin
        else {
            panic!("expected output origin");
        };
        assert_eq!(input_producer, switch_0);

        let b0_new_result = rvsdg[b0].value_results()[1].origin;
        let ValueOrigin::Output {
            producer: b0_new_producer,
            output: 0,
        } = b0_new_result
        else {
            panic!("expected output origin in b0");
        };
        assert!(rvsdg[b0_new_producer].is_const_u32());
        assert_eq!(rvsdg[b0_new_producer].expect_const_u32().value(), 0);

        let b1_new_result = rvsdg[b1].value_results()[1].origin;
        assert_eq!(
            b1_new_result,
            ValueOrigin::Output {
                producer: b1_val,
                output: 0
            }
        );
    }

    #[test]
    fn test_normalize_mixed_folding_case_index() {
        let mut module = Module::new(Symbol::from_ref("test"));
        let mut rvsdg = Rvsdg::new(module.ty.clone());
        let function = Function {
            name: Symbol::from_ref("f"),
            module: Symbol::from_ref("test"),
        };

        module.fn_sigs.register(
            function,
            FnSig {
                name: function.name,
                ty: TY_DUMMY,
                args: vec![],
                ret_ty: None,
            },
        );

        let (_, region) = rvsdg.register_function(&module, function, iter::empty());

        let bool_val = rvsdg.add_const_bool(region, true);
        let bool_pred =
            rvsdg.add_op_bool_to_branch_selector(region, ValueInput::output(TY_BOOL, bool_val, 0));

        let switch_0 = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, bool_pred, 0)],
            vec![ValueOutput::new(TY_PREDICATE)],
            None,
        );
        let b0 = rvsdg.add_switch_branch(switch_0);
        // Nested switch in b0 to produce an Index
        let b0_bool_val = rvsdg.add_const_bool(b0, true);
        let b0_bool_pred =
            rvsdg.add_op_bool_to_branch_selector(b0, ValueInput::output(TY_BOOL, b0_bool_val, 0));
        let nested_switch = rvsdg.add_switch(
            b0,
            vec![ValueInput::output(TY_PREDICATE, b0_bool_pred, 0)],
            vec![ValueOutput::new(TY_PREDICATE)],
            None,
        );
        let nb0 = rvsdg.add_switch_branch(nested_switch);
        let nc0 = rvsdg.add_const_predicate(nb0, 0);
        rvsdg.reconnect_region_result(
            nb0,
            0,
            ValueOrigin::Output {
                producer: nc0,
                output: 0,
            },
        );
        let nb1 = rvsdg.add_switch_branch(nested_switch);
        let nc1 = rvsdg.add_const_predicate(nb1, 1);
        rvsdg.reconnect_region_result(
            nb1,
            0,
            ValueOrigin::Output {
                producer: nc1,
                output: 0,
            },
        );

        rvsdg.reconnect_region_result(
            b0,
            0,
            ValueOrigin::Output {
                producer: nested_switch,
                output: 0,
            },
        );

        let b1 = rvsdg.add_switch_branch(switch_0);
        let b1_val = rvsdg.add_const_u32(b1, 5);
        let b1_pred = rvsdg.add_op_case_to_branch_selector(
            b1,
            ValueInput::output(TY_U32, b1_val, 0),
            Int::U32,
            vec![BranchCase::from(0u32), BranchCase::from(1u32)], // Identity mapping for 3 branches
        );
        rvsdg.reconnect_region_result(
            b1,
            0,
            ValueOrigin::Output {
                producer: b1_pred,
                output: 0,
            },
        );

        let switch_1 = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, switch_0, 0)],
            vec![],
            None,
        );
        rvsdg.add_switch_branch(switch_1);
        rvsdg.add_switch_branch(switch_1);
        rvsdg.add_switch_branch(switch_1);

        let mut normalizer = BranchSelectorNormalizer::new();
        normalizer.transform_region(&mut rvsdg, region);

        let branch_selector = rvsdg[switch_1].expect_switch().branch_selector();
        let ValueOrigin::Output { producer, .. } = branch_selector.origin else {
            panic!("expected output origin");
        };

        // Folded value should be Index
        assert!(rvsdg[producer].is_op_case_to_branch_selector());
        let cases = rvsdg[producer].expect_op_case_to_branch_selector().cases();
        assert_eq!(cases, &[BranchCase::from(0u32), BranchCase::from(1u32)]);
        let input = rvsdg[producer].value_inputs()[0];
        assert_eq!(input.ty, TY_U32);
        let ValueOrigin::Output {
            producer: input_producer,
            output: 1,
        } = input.origin
        else {
            panic!("expected output origin");
        };
        assert_eq!(input_producer, switch_0);

        let b0_new_result = rvsdg[b0].value_results()[1].origin;
        assert_eq!(
            b0_new_result,
            ValueOrigin::Output {
                producer: nested_switch,
                output: 1
            }
        );

        let nb0_new_result = rvsdg[nb0].value_results()[1].origin;
        let ValueOrigin::Output {
            producer: nb0_new_producer,
            output: 0,
        } = nb0_new_result
        else {
            panic!("expected output origin");
        };
        assert_eq!(rvsdg[nb0_new_producer].expect_const_u32().value(), 0);

        let nb1_new_result = rvsdg[nb1].value_results()[1].origin;
        let ValueOrigin::Output {
            producer: nb1_new_producer,
            output: 0,
        } = nb1_new_result
        else {
            panic!("expected output origin");
        };
        assert_eq!(rvsdg[nb1_new_producer].expect_const_u32().value(), 1);

        let b1_new_result = rvsdg[b1].value_results()[1].origin;
        assert_eq!(
            b1_new_result,
            ValueOrigin::Output {
                producer: b1_val,
                output: 0
            }
        );
    }

    #[test]
    fn test_normalize_signed_case_fallback() {
        let mut module = Module::new(Symbol::from_ref("test"));
        let mut rvsdg = Rvsdg::new(module.ty.clone());
        let function = Function {
            name: Symbol::from_ref("f"),
            module: Symbol::from_ref("test"),
        };

        module.fn_sigs.register(
            function,
            FnSig {
                name: function.name,
                ty: TY_DUMMY,
                args: vec![],
                ret_ty: None,
            },
        );

        let (_, region) = rvsdg.register_function(&module, function, iter::empty());

        let selector = rvsdg.add_const_predicate(region, 0);
        let source = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, selector, 0)],
            vec![ValueOutput::new(TY_PREDICATE)],
            None,
        );

        let alternative = rvsdg.add_switch_branch(source);
        let alternative_value = rvsdg.add_const_fallback(alternative, TY_PREDICATE);
        rvsdg.reconnect_region_result(
            alternative,
            0,
            ValueInput::output(TY_PREDICATE, alternative_value, 0).origin,
        );

        let mapped = rvsdg.add_switch_branch(source);
        let payload = rvsdg.add_const_i32(mapped, -7);
        let mapped_selector = rvsdg.add_op_case_to_branch_selector(
            mapped,
            ValueInput::output(TY_I32, payload, 0),
            Int::I32,
            vec![BranchCase::from(-7i32)],
        );
        rvsdg.reconnect_region_result(
            mapped,
            0,
            ValueInput::output(TY_PREDICATE, mapped_selector, 0).origin,
        );

        let consumer = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, source, 0)],
            vec![],
            None,
        );
        rvsdg.add_switch_branch(consumer);
        rvsdg.add_switch_branch(consumer);

        BranchSelectorNormalizer::new().transform_region(&mut rvsdg, region);

        assert_eq!(rvsdg[source].value_outputs()[1].ty, TY_I32);

        let ValueOrigin::Output {
            producer,
            output: 0,
        } = rvsdg[consumer].expect_switch().branch_selector().origin
        else {
            panic!("expected normalization node");
        };
        assert_eq!(
            rvsdg[producer].value_inputs()[0],
            ValueInput::output(TY_I32, source, 1)
        );
        let op = rvsdg[producer].expect_op_case_to_branch_selector();
        assert_eq!(op.encoding(), Int::I32);
        assert_eq!(op.cases(), &[BranchCase::from(-7i32)]);

        let ValueOrigin::Output {
            producer,
            output: 0,
        } = rvsdg[alternative].value_results()[1].origin
        else {
            panic!("expected constant alternative");
        };
        assert_eq!(rvsdg[producer].expect_const_i32().value(), 0);
        assert_eq!(
            rvsdg[mapped].value_results()[1].origin,
            ValueInput::output(TY_I32, payload, 0).origin
        );
    }

    #[test]
    fn test_normalize_signed_case_constant() {
        let mut module = Module::new(Symbol::from_ref("test"));
        let mut rvsdg = Rvsdg::new(module.ty.clone());
        let function = Function {
            name: Symbol::from_ref("f"),
            module: Symbol::from_ref("test"),
        };

        module.fn_sigs.register(
            function,
            FnSig {
                name: function.name,
                ty: TY_DUMMY,
                args: vec![],
                ret_ty: None,
            },
        );

        let (_, region) = rvsdg.register_function(&module, function, iter::empty());

        let selector = rvsdg.add_const_predicate(region, 0);
        let source = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, selector, 0)],
            vec![ValueOutput::new(TY_PREDICATE)],
            None,
        );

        let alternative = rvsdg.add_switch_branch(source);
        let alternative_value = rvsdg.add_const_predicate(alternative, 1);
        rvsdg.reconnect_region_result(
            alternative,
            0,
            ValueInput::output(TY_PREDICATE, alternative_value, 0).origin,
        );

        let mapped = rvsdg.add_switch_branch(source);
        let payload = rvsdg.add_const_i32(mapped, -7);
        let mapped_selector = rvsdg.add_op_case_to_branch_selector(
            mapped,
            ValueInput::output(TY_I32, payload, 0),
            Int::I32,
            vec![BranchCase::from(0i32)],
        );
        rvsdg.reconnect_region_result(
            mapped,
            0,
            ValueInput::output(TY_PREDICATE, mapped_selector, 0).origin,
        );

        let consumer = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, source, 0)],
            vec![],
            None,
        );
        rvsdg.add_switch_branch(consumer);
        rvsdg.add_switch_branch(consumer);

        BranchSelectorNormalizer::new().transform_region(&mut rvsdg, region);

        assert_eq!(rvsdg[source].value_outputs()[1].ty, TY_U32);

        let ValueOrigin::Output {
            producer,
            output: 0,
        } = rvsdg[consumer].expect_switch().branch_selector().origin
        else {
            panic!("expected normalization node");
        };
        assert_eq!(
            rvsdg[producer].value_inputs()[0],
            ValueInput::output(TY_U32, source, 1)
        );
        let op = rvsdg[producer].expect_op_case_to_branch_selector();
        assert_eq!(op.encoding(), Int::U32);
        assert_eq!(op.cases(), &[BranchCase::from(0u32)]);

        let ValueOrigin::Output {
            producer,
            output: 0,
        } = rvsdg[alternative].value_results()[1].origin
        else {
            panic!("expected constant alternative");
        };
        assert_eq!(rvsdg[producer].expect_const_u32().value(), 1);

        let ValueOrigin::Output {
            producer,
            output: 0,
        } = rvsdg[mapped].value_results()[1].origin
        else {
            panic!("expected signed-to-unsigned conversion");
        };
        assert!(rvsdg[producer].is_op_convert_to_u32());
        assert_eq!(
            rvsdg[producer].value_inputs()[0],
            ValueInput::output(TY_I32, payload, 0)
        );
    }

    #[test]
    fn test_normalize_unsigned_case_fallback() {
        let mut module = Module::new(Symbol::from_ref("test"));
        let mut rvsdg = Rvsdg::new(module.ty.clone());
        let function = Function {
            name: Symbol::from_ref("f"),
            module: Symbol::from_ref("test"),
        };

        module.fn_sigs.register(
            function,
            FnSig {
                name: function.name,
                ty: TY_DUMMY,
                args: vec![],
                ret_ty: None,
            },
        );

        let (_, region) = rvsdg.register_function(&module, function, iter::empty());

        let selector = rvsdg.add_const_predicate(region, 0);
        let source = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, selector, 0)],
            vec![ValueOutput::new(TY_PREDICATE)],
            None,
        );

        let alternative = rvsdg.add_switch_branch(source);
        let alternative_value = rvsdg.add_const_fallback(alternative, TY_PREDICATE);
        rvsdg.reconnect_region_result(
            alternative,
            0,
            ValueInput::output(TY_PREDICATE, alternative_value, 0).origin,
        );

        let mapped = rvsdg.add_switch_branch(source);
        let payload = rvsdg.add_const_u32(mapped, 7);
        let mapped_selector = rvsdg.add_op_case_to_branch_selector(
            mapped,
            ValueInput::output(TY_U32, payload, 0),
            Int::U32,
            vec![BranchCase::from(7u32)],
        );
        rvsdg.reconnect_region_result(
            mapped,
            0,
            ValueInput::output(TY_PREDICATE, mapped_selector, 0).origin,
        );

        let consumer = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, source, 0)],
            vec![],
            None,
        );
        rvsdg.add_switch_branch(consumer);
        rvsdg.add_switch_branch(consumer);

        BranchSelectorNormalizer::new().transform_region(&mut rvsdg, region);

        assert_eq!(rvsdg[source].value_outputs()[1].ty, TY_U32);

        let ValueOrigin::Output {
            producer,
            output: 0,
        } = rvsdg[consumer].expect_switch().branch_selector().origin
        else {
            panic!("expected normalization node");
        };
        assert_eq!(
            rvsdg[producer].value_inputs()[0],
            ValueInput::output(TY_U32, source, 1)
        );
        let op = rvsdg[producer].expect_op_case_to_branch_selector();
        assert_eq!(op.encoding(), Int::U32);
        assert_eq!(op.cases(), &[BranchCase::from(7u32)]);

        let ValueOrigin::Output {
            producer,
            output: 0,
        } = rvsdg[alternative].value_results()[1].origin
        else {
            panic!("expected constant alternative");
        };
        assert_eq!(rvsdg[producer].expect_const_u32().value(), 0);
        assert_eq!(
            rvsdg[mapped].value_results()[1].origin,
            ValueInput::output(TY_U32, payload, 0).origin
        );
    }

    #[test]
    fn test_normalize_bool_fallback() {
        let mut module = Module::new(Symbol::from_ref("test"));
        let mut rvsdg = Rvsdg::new(module.ty.clone());
        let function = Function {
            name: Symbol::from_ref("f"),
            module: Symbol::from_ref("test"),
        };

        module.fn_sigs.register(
            function,
            FnSig {
                name: function.name,
                ty: TY_DUMMY,
                args: vec![],
                ret_ty: None,
            },
        );

        let (_, region) = rvsdg.register_function(&module, function, iter::empty());

        let selector = rvsdg.add_const_predicate(region, 0);
        let source = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, selector, 0)],
            vec![ValueOutput::new(TY_PREDICATE)],
            None,
        );

        let alternative = rvsdg.add_switch_branch(source);
        let alternative_value = rvsdg.add_const_fallback(alternative, TY_PREDICATE);
        rvsdg.reconnect_region_result(
            alternative,
            0,
            ValueInput::output(TY_PREDICATE, alternative_value, 0).origin,
        );

        let mapped = rvsdg.add_switch_branch(source);
        let payload = rvsdg.add_const_bool(mapped, true);
        let mapped_selector =
            rvsdg.add_op_bool_to_branch_selector(mapped, ValueInput::output(TY_BOOL, payload, 0));
        rvsdg.reconnect_region_result(
            mapped,
            0,
            ValueInput::output(TY_PREDICATE, mapped_selector, 0).origin,
        );

        let consumer = rvsdg.add_switch(
            region,
            vec![ValueInput::output(TY_PREDICATE, source, 0)],
            vec![],
            None,
        );
        rvsdg.add_switch_branch(consumer);
        rvsdg.add_switch_branch(consumer);

        BranchSelectorNormalizer::new().transform_region(&mut rvsdg, region);

        assert_eq!(rvsdg[source].value_outputs()[1].ty, TY_BOOL);

        let ValueOrigin::Output {
            producer,
            output: 0,
        } = rvsdg[consumer].expect_switch().branch_selector().origin
        else {
            panic!("expected normalization node");
        };
        assert!(rvsdg[producer].is_op_bool_to_branch_selector());
        assert_eq!(
            rvsdg[producer].value_inputs()[0],
            ValueInput::output(TY_BOOL, source, 1)
        );

        let ValueOrigin::Output {
            producer,
            output: 0,
        } = rvsdg[alternative].value_results()[1].origin
        else {
            panic!("expected constant alternative");
        };
        assert_eq!(rvsdg[producer].expect_const_bool().value(), false);
        assert_eq!(
            rvsdg[mapped].value_results()[1].origin,
            ValueInput::output(TY_BOOL, payload, 0).origin
        );
    }
}
