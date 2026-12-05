use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::Module;
use crate::intrinsic::Intrinsic;
use crate::rvsdg::{
    Connectivity, IntrinsicNode, Node, Region, Rvsdg, SimpleNode, StateOrigin, ValueInput,
    ValueOrigin, ValueOutput,
};

struct IntrinsicNodeReplication<T> {
    dst_region: Region,
    intrinsic: T,
    value_inputs: SmallVec<[ValueInput; 6]>,
    state_origin: Option<StateOrigin>,
}

impl<T> IntrinsicNodeReplication<T>
where
    T: Intrinsic,
    SimpleNode: From<IntrinsicNode<T>>,
{
    fn apply(self, rvsdg: &mut Rvsdg) -> Node {
        let IntrinsicNodeReplication {
            dst_region,
            intrinsic,
            value_inputs,
            state_origin,
        } = self;

        rvsdg.add_intrinsic_op(dst_region, intrinsic, value_inputs, state_origin)
    }
}

struct RegionReplicator<'a, 'b> {
    module: &'a mut Module,
    rvsdg: &'b mut Rvsdg,
    src_region: Region,
    dst_region: Region,

    /// A mapping from the inlined function's arguments to the new value origins at the call site.
    ///
    /// Since arguments are identified by a contiguous range of indices, we can use a vec rather
    /// than a hash map to record this mapping.
    value_argument_mapping: Vec<ValueOrigin>,

    state_argument_mapping: Option<StateOrigin>,
    node_mapping: FxHashMap<Node, Node>,
}

impl<'a, 'b> RegionReplicator<'a, 'b> {
    fn new(
        module: &'a mut Module,
        rvsdg: &'b mut Rvsdg,
        src_region: Region,
        dst_region: Region,
        value_argument_mapping: Vec<ValueOrigin>,
        state_argument_mapping: Option<StateOrigin>,
    ) -> Self {
        Self {
            module,
            rvsdg,
            src_region,
            dst_region,
            value_argument_mapping,
            state_argument_mapping,
            node_mapping: Default::default(),
        }
    }

    fn replicate_region(&mut self) -> Vec<ValueOrigin> {
        let result_count = self.rvsdg[self.src_region].value_results().len();
        let mut result_mapping = Vec::with_capacity(result_count);

        for i in 0..result_count {
            let origin = self.rvsdg[self.src_region].value_results()[i].origin;

            if origin.is_placeholder() {
                panic!("cannot inline a function that still contains placeholder result origins");
            }

            match origin {
                ValueOrigin::Argument(i) => {
                    result_mapping.push(self.value_argument_mapping[i as usize]);
                }
                ValueOrigin::Output { producer, output } => {
                    let replicate_node = self.visit_node(producer);

                    result_mapping.push(ValueOrigin::Output {
                        producer: replicate_node,
                        output,
                    });
                }
            }
        }

        if let StateOrigin::Node(node) = *self.rvsdg[self.src_region].state_result() {
            self.visit_node(node);
        }

        result_mapping
    }

    fn visit_node(&mut self, node: Node) -> Node {
        // We want to replicate the function body in a bottom-up post-order; that is, we want to
        // start from the results, and then do a depth-first search up the inputs, until we reach
        // nodes that are either input-less, or for which all inputs are region arguments. If we
        // create nodes in this order at the call-site, then we guarantee that for nodes that
        // depend on other nodes, all such dependencies will have been created before the dependent
        // node. We maintain a node mapping so that we can map function body origins to call-site
        // origins. Because outputs can have multiple users, this can result in us visiting the same
        // node multiple times. However, we can get dual use out of a node mapping by using it as a
        // "visited" set.

        if let Some(replicate_node) = self.node_mapping.get(&node) {
            // We've already visited this node
            return *replicate_node;
        }

        // Make sure all dependencies are replicated first
        for i in 0..self.rvsdg[node].value_inputs().len() {
            let origin = self.rvsdg[node].value_inputs()[i].origin;

            if !origin.is_placeholder()
                && let ValueOrigin::Output { producer, .. } = origin
            {
                self.visit_node(producer);
            }
        }

        if let Some(state) = self.rvsdg[node].state()
            && let StateOrigin::Node(dependency) = state.origin
        {
            self.visit_node(dependency);
        }

        let replicate_node = self.replicate_node(node);

        self.node_mapping.insert(node, replicate_node);

        replicate_node
    }

    fn replicate_node(&mut self, node: Node) -> Node {
        use crate::rvsdg::rvsdg::NodeKind::*;
        use crate::rvsdg::rvsdg::SimpleNode::*;

        match self.rvsdg[node].kind() {
            Switch(_) => self.replicate_switch_node(node),
            Loop(_) => self.replicate_loop_node(node),
            Simple(ConstU32(_)) => self.replicate_const_u32_node(node),
            Simple(ConstI32(_)) => self.replicate_const_i32_node(node),
            Simple(ConstF32(_)) => self.replicate_const_f32_node(node),
            Simple(ConstBool(_)) => self.replicate_const_bool_node(node),
            Simple(ConstDiscriminant(_)) => self.replicate_const_discriminant_node(node),
            Simple(ConstPredicate(_)) => self.replicate_const_predicate_node(node),
            Simple(ConstFallback(_)) => self.replicate_const_fallback_node(node),
            Simple(OpAlloca(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpLoad(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpStore(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpExtractField(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpExtractElement(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpExtractDiscriminant(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpExtractVariant(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpFieldPtr(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpElementPtr(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpDiscriminantPtr(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpVariantPtr(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpGetDiscriminant(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpSetDiscriminant(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpOffsetSlice(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpGetSliceOffset(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpUnary(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpBinary(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpMax(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpMin(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpRoundToEven(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpSaturate(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpFloor(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpCeil(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpClamp(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpSelect(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpFract(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpFusedMulAdd(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpTrunc(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpSqrt(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpInverseSqrt(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpExp(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpExp2(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpLog(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpLog2(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpPowf(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpStep(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpSmoothStep(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpCos(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpAcos(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpCosh(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpAcosh(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpSin(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpAsin(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpSinh(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpAsinh(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpTan(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpAtan(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpTanh(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpAtanh(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpToRadians(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpToDegrees(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpVector(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpMatrix(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpCaseToBranchSelector(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpBoolToBranchSelector(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpBranchSelectorToCase(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpConvertToU32(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpConvertToI32(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpConvertToF32(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpConvertToBool(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpArrayLength(op)) => self
                .prepare_replicate_intrinsic_node(op)
                .apply(&mut self.rvsdg),
            Simple(OpCall(_)) => self.replicate_op_call_node(node),
            Simple(ValueProxy(_)) => self.replicate_value_proxy_node(node),
            Simple(Reaggregation(_)) => self.replicate_reaggregation_node(node),
            Function(_) | UniformBinding(_) | StorageBinding(_) | WorkgroupBinding(_)
            | Constant(_) => {
                panic!("node kind should not appear inside a region")
            }
        }
    }

    fn replicate_switch_node(&mut self, node: Node) -> Node {
        let data = self.rvsdg[node].expect_switch();
        let value_inputs = data
            .value_inputs()
            .iter()
            .map(|input| self.mapped_value_input(input))
            .collect();
        let value_outputs = data
            .value_outputs()
            .iter()
            .map(|output| ValueOutput::new(output.ty))
            .collect();
        let state_origin = data
            .state()
            .map(|state| self.mapped_state_origin(&state.origin));

        let replicate_node =
            self.rvsdg
                .add_switch(self.dst_region, value_inputs, value_outputs, state_origin);

        // Replicate each of the node's branch regions
        let branch_count = self.rvsdg[node].expect_switch().branches().len();
        for i in 0..branch_count {
            let src_region = self.rvsdg[node].expect_switch().branches()[i];
            let replicate_region = self.rvsdg.add_switch_branch(replicate_node);
            let value_argument_mapping = (0..self.rvsdg[src_region].value_arguments().len())
                .map(|i| ValueOrigin::Argument(i as u32))
                .collect();

            let mut region_replicator = RegionReplicator::new(
                self.module,
                self.rvsdg,
                src_region,
                replicate_region,
                value_argument_mapping,
                Some(StateOrigin::Argument),
            );

            let result_mapping = region_replicator.replicate_region();

            // Connect the replicated region's results
            for (i, origin) in result_mapping.into_iter().enumerate() {
                self.rvsdg
                    .reconnect_region_result(replicate_region, i as u32, origin);
            }
        }

        replicate_node
    }

    fn replicate_loop_node(&mut self, node: Node) -> Node {
        let data = self.rvsdg[node].expect_loop();
        let value_inputs = data
            .value_inputs()
            .iter()
            .map(|input| self.mapped_value_input(input))
            .collect();
        let state_origin = data
            .state()
            .map(|state| self.mapped_state_origin(&state.origin));
        let src_region = data.loop_region();

        let (replicate_node, replicate_region) =
            self.rvsdg
                .add_loop(self.dst_region, value_inputs, state_origin);

        let value_argument_mapping = (0..self.rvsdg[src_region].value_arguments().len())
            .map(|i| ValueOrigin::Argument(i as u32))
            .collect();

        let mut region_replicator = RegionReplicator::new(
            self.module,
            self.rvsdg,
            src_region,
            replicate_region,
            value_argument_mapping,
            Some(StateOrigin::Argument),
        );

        let result_mapping = region_replicator.replicate_region();

        // Connect the replicated region's results
        for (i, origin) in result_mapping.into_iter().enumerate() {
            self.rvsdg
                .reconnect_region_result(replicate_region, i as u32, origin);
        }

        replicate_node
    }

    fn replicate_const_u32_node(&mut self, node: Node) -> Node {
        let value = self.rvsdg[node].expect_const_u32().value();

        self.rvsdg.add_const_u32(self.dst_region, value)
    }

    fn replicate_const_i32_node(&mut self, node: Node) -> Node {
        let value = self.rvsdg[node].expect_const_i32().value();

        self.rvsdg.add_const_i32(self.dst_region, value)
    }

    fn replicate_const_f32_node(&mut self, node: Node) -> Node {
        let value = self.rvsdg[node].expect_const_f32().value();

        self.rvsdg.add_const_f32(self.dst_region, value)
    }

    fn replicate_const_bool_node(&mut self, node: Node) -> Node {
        let value = self.rvsdg[node].expect_const_bool().value();

        self.rvsdg.add_const_bool(self.dst_region, value)
    }

    fn replicate_const_predicate_node(&mut self, node: Node) -> Node {
        let value = self.rvsdg[node].expect_const_predicate().value();

        self.rvsdg.add_const_predicate(self.dst_region, value)
    }

    fn replicate_const_discriminant_node(&mut self, node: Node) -> Node {
        let value = self.rvsdg[node].expect_const_discriminant().value();

        self.rvsdg.add_const_discriminant(self.dst_region, value)
    }

    fn replicate_const_fallback_node(&mut self, node: Node) -> Node {
        let ty = self.rvsdg[node].expect_const_fallback().ty();

        self.rvsdg.add_const_fallback(self.dst_region, ty)
    }

    /// Prepares a replication operation for an [IntrinsicNode], but does not yet apply it to the
    /// RVSDG.
    ///
    /// The replication can subsequently be applied to the RVSDG by calling
    /// [IntrinsicNodeReplication::apply].
    ///
    /// Splitting the replication into two steps allows us to side-step borrow issues.
    fn prepare_replicate_intrinsic_node<T>(
        &self,
        node: &IntrinsicNode<T>,
    ) -> IntrinsicNodeReplication<T>
    where
        T: Intrinsic + Clone,
    {
        let value_inputs: SmallVec<[ValueInput; 6]> = node
            .value_inputs()
            .iter()
            .map(|i| self.mapped_value_input(i))
            .collect();
        let state_origin = node
            .state()
            .map(|state| self.mapped_state_origin(&state.origin));

        IntrinsicNodeReplication {
            dst_region: self.dst_region,
            intrinsic: node.intrinsic().clone(),
            value_inputs,
            state_origin,
        }
    }

    fn replicate_op_call_node(&mut self, node: Node) -> Node {
        let data = self.rvsdg[node].expect_op_call();
        let fn_input = self.mapped_value_input(data.fn_input());
        let argument_inputs = data
            .argument_inputs()
            .iter()
            .map(|input| self.mapped_value_input(input))
            .collect::<Vec<_>>();
        let state_origin = self.mapped_state_origin(&data.state().unwrap().origin);

        self.rvsdg.add_op_call(
            self.module,
            self.dst_region,
            fn_input,
            argument_inputs,
            state_origin,
        )
    }

    fn replicate_value_proxy_node(&mut self, node: Node) -> Node {
        let data = self.rvsdg[node].expect_value_proxy();
        let input = self.mapped_value_input(data.input());

        self.rvsdg.add_value_proxy(self.dst_region, input)
    }

    fn replicate_reaggregation_node(&mut self, node: Node) -> Node {
        let data = self.rvsdg[node].expect_reaggregation();
        let original_input = self.mapped_value_input(data.original());
        let part_inputs = data
            .parts()
            .iter()
            .map(|input| self.mapped_value_input(input))
            .collect::<Vec<_>>();

        self.rvsdg
            .add_reaggregation(self.dst_region, original_input, part_inputs)
    }

    fn mapped_value_input(&self, input: &ValueInput) -> ValueInput {
        let origin = match input.origin {
            ValueOrigin::Argument(i) => self.value_argument_mapping[i as usize],
            ValueOrigin::Output { producer, output } => ValueOrigin::Output {
                producer: self
                    .node_mapping
                    .get(&producer)
                    .copied()
                    .expect("producer should have been visited earlier"),
                output,
            },
        };

        ValueInput {
            ty: input.ty,
            origin,
        }
    }

    fn mapped_state_origin(&self, origin: &StateOrigin) -> StateOrigin {
        match *origin {
            StateOrigin::Argument => self
                .state_argument_mapping
                .expect("a state argument should have been provided for a region that uses state"),
            StateOrigin::Node(node) => StateOrigin::Node(
                self.node_mapping
                    .get(&node)
                    .copied()
                    .expect("dependency should have been visited earlier"),
            ),
        }
    }
}

pub fn replicate_region(
    module: &mut Module,
    rvsdg: &mut Rvsdg,
    src_region: Region,
    dst_region: Region,
    value_argument_mapping: Vec<ValueOrigin>,
    state_argument_mapping: Option<StateOrigin>,
) -> Vec<ValueOrigin> {
    let mut region_replicator = RegionReplicator::new(
        module,
        rvsdg,
        src_region,
        dst_region,
        value_argument_mapping,
        state_argument_mapping,
    );

    region_replicator.replicate_region()
}

/// Replaces a [Switch] node by inlining one of its branches.
///
/// This transformation is appropriate when it can be proved that a given [Switch] node will always
/// select the same branch (for example, a switch with a boolean branch-selector that can be proved
/// to always be `true`).
///
/// This removes the [Switch] node from the RVSDG.
pub fn inline_switch_branch(
    module: &mut Module,
    rvsdg: &mut Rvsdg,
    switch_node: Node,
    branch: usize,
) {
    let data = rvsdg[switch_node].expect_switch();
    let output_count = data.value_outputs().len();
    let src_region = data.branches()[branch];
    let dst_region = rvsdg[switch_node].region();
    let value_argument_mapping = data.entry_inputs().iter().map(|i| i.origin).collect();
    let state_argument_mapping = rvsdg[switch_node].state().map(|s| s.origin);

    let result_mapping = replicate_region(
        module,
        rvsdg,
        src_region,
        dst_region,
        value_argument_mapping,
        state_argument_mapping,
    );

    for i in 0..output_count {
        rvsdg.reconnect_value_users(
            dst_region,
            ValueOrigin::Output {
                producer: switch_node,
                output: i as u32,
            },
            result_mapping[i],
        );
    }

    rvsdg.remove_node(switch_node);
}
