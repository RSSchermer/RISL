use std::ops::Index;

use index_vec::IndexVec;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::cfg::analyze::item_dependencies::{Item, ItemDependencies, item_dependencies};
use crate::cfg::transform::branch_restructuring::restructure_branches;
use crate::cfg::transform::exit_restructuring::restructure_exit;
use crate::cfg::transform::loop_restructuring::restructure_loops;
use crate::cfg::transform::unreachable_terminator_elimination::eliminate_unreachable_terminators;
use crate::cfg::{
    Assign, BasicBlock, Bind, BranchSelector, Cfg, InlineConst, IntrinsicOp, LocalBinding, OpCall,
    RootIdentifier, StatementData, Terminator, Uninitialized, Value,
};
use crate::cfg_to_rvsdg::control_tree::{
    BranchingNode, ControlTree, ControlTreeNode, ControlTreeNodeKind, LinearNode, LoopNode,
    SliceAnnotation, annotate_demand, annotate_item_dependencies, annotate_read_write,
    annotate_state_use,
};
use crate::intrinsic::Intrinsic;
use crate::rvsdg::{Node, Region, Rvsdg, StateOrigin, ValueInput, ValueOrigin, ValueOutput};
use crate::ty::{Int, TY_BOOL, TY_F32, TY_I32, TY_PREDICATE, TY_U32, Type};
use crate::{BranchCase, Function, Module, rvsdg};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum InputState {
    Value(LocalBinding),
    Item(Item),
}

/// Keeps track of the most recent source of a [Value] or [Item] data dependency in a region's
/// RVSDG during construction.
///
/// When translating CFG construct to RVSDG constructs we need to map the [Value] and [Item]
/// operands of the CFG construct, to region arguments or sibling node outputs that represent the
/// corresponding data origin in the RVSDG. Whenever we begin a new region, we insert such mappings
/// into this tracker for each of the regions arguments. Subsequently, whenever a node is added to
/// the region that outputs a value, we insert another mapping or - if a mapping was already present
/// for the value/item (this can happen; we don't require the CFG be in SSA form) - we update the
/// existing mapping.
///
/// Whenever we add a node that requires inputs, we resolve them from the tracker. Walking the
/// [ControlTree] (that we use to construct the RVSDG) in post-order, should ensure that any input
/// requirements that a node may have, should have already been added to the tracker when visiting
/// prior nodes, thus such lookups should never fail.
#[derive(Clone, Debug)]
struct InputStateTracker {
    state: FxHashMap<InputState, ValueInput>,
    current_arg_index: u32,
}

impl InputStateTracker {
    fn new() -> Self {
        InputStateTracker {
            state: Default::default(),
            current_arg_index: 0,
        }
    }

    fn insert_value(&mut self, value: LocalBinding, input: ValueInput) {
        self.state.insert(InputState::Value(value), input);
    }

    fn insert_value_arg(&mut self, cfg: &Cfg, value: LocalBinding) {
        let ty = cfg[value].ty();
        let input = ValueInput {
            ty,
            origin: ValueOrigin::Argument(self.current_arg_index),
        };

        self.state.insert(InputState::Value(value), input);
        self.current_arg_index += 1;
    }

    fn insert_item_arg(&mut self, item: Item, ty: Type) {
        let input = ValueInput {
            ty,
            origin: ValueOrigin::Argument(self.current_arg_index),
        };

        self.state.insert(InputState::Item(item), input);
        self.current_arg_index += 1;
    }

    fn insert_value_node(&mut self, cfg: &Cfg, value: LocalBinding, producer: Node, output: u32) {
        let ty = cfg[value].ty();
        let input = ValueInput {
            ty,
            origin: ValueOrigin::Output { producer, output },
        };

        self.state.insert(InputState::Value(value), input);
    }
}

impl Index<LocalBinding> for InputStateTracker {
    type Output = ValueInput;

    fn index(&self, value: LocalBinding) -> &Self::Output {
        if let Some(input) = self.state.get(&InputState::Value(value)) {
            input
        } else {
            panic!("no input found for value `{:?}`", value);
        }
    }
}

impl Index<Item> for InputStateTracker {
    type Output = ValueInput;

    fn index(&self, item: Item) -> &Self::Output {
        self.state
            .get(&InputState::Item(item))
            .expect("no input found for item")
    }
}

struct RegionBuilder<'a> {
    region: Region,
    module: &'a mut Module,
    control_tree: &'a ControlTree,
    cfg: &'a Cfg,
    item_dependencies: &'a SliceAnnotation<Item>,
    demand: &'a SliceAnnotation<LocalBinding>,
    state_use: &'a IndexVec<ControlTreeNode, bool>,
    rvsdg: &'a mut Rvsdg,
    input_state_tracker: InputStateTracker,
    state_origin: StateOrigin,
}

impl<'a> RegionBuilder<'a> {
    fn visit_node_expect_linear(&mut self, node: ControlTreeNode, post_demand: &[LocalBinding]) {
        let data = self.control_tree[node].expect_linear();

        self.visit_linear_node(data, post_demand);
    }

    fn visit_node(&mut self, node: ControlTreeNode, post_demand: &[LocalBinding]) {
        match &self.control_tree[node] {
            ControlTreeNodeKind::BasicBlock(bb) => self.visit_basic_block(*bb),
            ControlTreeNodeKind::Linear(data) => self.visit_linear_node(data, post_demand),
            ControlTreeNodeKind::Branching(data) => {
                self.visit_branching_node((node, data), post_demand)
            }
            ControlTreeNodeKind::Loop(data) => self.visit_loop_node((node, data)),
        }
    }

    fn visit_linear_node(&mut self, data: &LinearNode, post_demand: &[LocalBinding]) {
        for i in 0..data.children.len() {
            let child = data.children[i];

            let child_post_demand = if let Some(next_sibling) = data.children.get(i + 1) {
                self.demand.get(*next_sibling)
            } else {
                post_demand
            };

            self.visit_node(child, child_post_demand);
        }
    }

    fn visit_branching_node(
        &mut self,
        (node, data): (ControlTreeNode, &BranchingNode),
        post_demand: &[LocalBinding],
    ) {
        let item_deps = self.item_dependencies.get(node);
        let demand = self.demand.get(node);
        let uses_state = self.state_use[node];

        let selector = self.cfg[data.selector_bb]
            .terminator()
            .expect_branch()
            .selector();

        let selector_node = match selector {
            BranchSelector::Bool(value) => self
                .rvsdg
                .add_op_bool_to_branch_selector(self.region, self.input_state_tracker[*value]),
            BranchSelector::Case {
                encoding,
                value,
                cases,
            } => self.rvsdg.add_op_case_to_branch_selector(
                self.region,
                self.input_state_tracker[*value],
                *encoding,
                cases.iter().copied(),
            ),
            // We represent a `U32` branch-selector as a "case" selector where the cases are
            // consecutive integers starting from `0`, with one fewer case than the number of
            // branches.
            BranchSelector::U32(value) => self.rvsdg.add_op_case_to_branch_selector(
                self.region,
                self.input_state_tracker[*value],
                Int::U32,
                (0..data.branches.len() as u32 - 1).map(BranchCase::from),
            ),
            BranchSelector::Single => unreachable!(
                "a basic-block with a single branch terminator should not lead into a branching \
                node"
            ),
        };

        let mut value_inputs = Vec::with_capacity(item_deps.len() + demand.len() + 1);

        value_inputs.push(ValueInput::output(TY_PREDICATE, selector_node, 0));

        // We need to construct the input state for the branch regions, based on the inputs to the
        // switch node. Each region builder for a branch's sub-region will start with a copy of this
        // tracker.
        let mut branch_input_state = InputStateTracker::new();

        for value in demand {
            value_inputs.push(self.input_state_tracker[*value]);
            branch_input_state.insert_value_arg(self.cfg, *value);
        }

        for dep in item_deps {
            value_inputs.push(self.input_state_tracker[*dep]);
            branch_input_state.insert_item_arg(*dep, dep.ty(self.module));
        }

        // The branching node needs to output the values that its next sibling demands.
        //
        // Note that we don't have a node handle for the switch node yet, so we'll have to update
        // the input state tracker later.
        let value_outputs = post_demand
            .iter()
            .map(|value| ValueOutput::new(self.cfg[*value].ty()))
            .collect();

        let state_origin = uses_state.then(|| self.state_origin);

        // Add the switch node itself
        let node = self
            .rvsdg
            .add_switch(self.region, value_inputs, value_outputs, state_origin);

        // Add each of the branches
        for branch in &data.branches {
            let region = self.rvsdg.add_switch_branch(node);
            let mut branch_builder = self.subregion_builder(region, branch_input_state.clone());

            branch_builder.visit_node_expect_linear(*branch, post_demand);

            // If the switch node has output demand, then connect the results of the branch region
            for (i, value) in post_demand.iter().enumerate() {
                branch_builder.connect_value_result(i as u32, value.into());
            }
        }

        // Now that we have a node handle, update the input state tracker with the switch node's
        // outputs
        for (i, value) in post_demand.iter().enumerate() {
            self.input_state_tracker
                .insert_value_node(self.cfg, *value, node, i as u32);
        }

        // Keep track of the state tail
        if uses_state {
            self.state_origin = StateOrigin::Node(node);
        }
    }

    fn visit_loop_node(&mut self, (node, data): (ControlTreeNode, &LoopNode)) {
        let &BranchSelector::Bool(reentry_condition) = self.cfg[data.tail_bb]
            .terminator()
            .expect_branch()
            .selector()
        else {
            panic!("expected the selector of a loop tail to be a boolean after loop restructuring");
        };

        let item_deps = self.item_dependencies.get(node);
        let demand = self.demand.get(node);
        let uses_state = self.state_use[node];

        let mut value_inputs = Vec::with_capacity(item_deps.len() + demand.len());
        let mut inner_input_state = InputStateTracker::new();

        // Ensure value origins are available for every value demanded in the loop-body, including
        // values that may not yet be initialized (by adding "fallback" values).
        self.ensure_value_origins(demand);

        for value in demand {
            value_inputs.push(self.input_state_tracker[*value]);
            inner_input_state.insert_value_arg(self.cfg, *value);
        }

        for dep in item_deps {
            value_inputs.push(self.input_state_tracker[*dep]);
            inner_input_state.insert_item_arg(*dep, dep.ty(self.module));
        }

        let state_origin = uses_state.then(|| self.state_origin);

        let (node, region) = self.rvsdg.add_loop(self.region, value_inputs, state_origin);

        let mut inner_builder = self.subregion_builder(region, inner_input_state);

        inner_builder.visit_node_expect_linear(data.inner, demand);

        // Connect the re-entry predicate result
        inner_builder.connect_value_result(0, reentry_condition.into());

        // Connect the results based on the demand.
        for (i, value) in demand.iter().enumerate() {
            // The first result is the re-entry predicate, the demand-based results follow, so shift
            // the index by 1.
            let result_index = i as u32 + 1;

            inner_builder.connect_value_result(result_index, value.into());
        }

        // Connect the item-dependency results.
        for (i, dep) in item_deps.iter().enumerate() {
            let result_index = demand.len() + i + 1;

            inner_builder.connect_item_result(result_index as u32, *dep);
        }

        // Now that we have a node handle, update the input state tracker with the loop node's
        // outputs
        for (i, value) in demand.iter().enumerate() {
            self.input_state_tracker
                .insert_value_node(self.cfg, *value, node, i as u32);
        }

        // Keep track of the state tail
        if uses_state {
            self.state_origin = StateOrigin::Node(node);
        }
    }

    fn visit_basic_block(&mut self, bb: BasicBlock) {
        let data = &self.cfg[bb];

        for statement in data.statements() {
            self.visit_statement(&self.cfg[*statement]);
        }

        if let Terminator::Return(Some(value)) = data.terminator() {
            // Restructuring should have left only a single return terminator (if any), and it
            // should belong to the last child of the control tree's root linear node, so we know we
            // should currently be in a function's top-level region. We can therefore simply connect
            // the return value to result `0` of the current region.
            self.connect_value_result(0, *value);
        }
    }

    fn visit_statement(&mut self, statement: &StatementData) {
        match statement {
            StatementData::Assign(op) => self.visit_assign(op),
            StatementData::Bind(op) => self.visit_bind(op),
            StatementData::Uninitialized(op) => self.visit_uninitialized(op),
            StatementData::OpAlloca(op) => self.visit_intrinsic_op(op),
            StatementData::OpLoad(op) => self.visit_intrinsic_op(op),
            StatementData::OpStore(op) => self.visit_intrinsic_op(op),
            StatementData::OpExtractElement(op) => self.visit_intrinsic_op(op),
            StatementData::OpExtractField(op) => self.visit_intrinsic_op(op),
            StatementData::OpElementPtr(op) => self.visit_intrinsic_op(op),
            StatementData::OpFieldPtr(op) => self.visit_intrinsic_op(op),
            StatementData::OpVariantPtr(op) => self.visit_intrinsic_op(op),
            StatementData::OpGetDiscriminant(op) => self.visit_intrinsic_op(op),
            StatementData::OpSetDiscriminant(op) => self.visit_intrinsic_op(op),
            StatementData::OpOffsetSlice(op) => self.visit_intrinsic_op(op),
            StatementData::OpUnary(op) => self.visit_intrinsic_op(op),
            StatementData::OpBinary(op) => self.visit_intrinsic_op(op),
            StatementData::OpMax(op) => self.visit_intrinsic_op(op),
            StatementData::OpMin(op) => self.visit_intrinsic_op(op),
            StatementData::OpRoundToEven(op) => self.visit_intrinsic_op(op),
            StatementData::OpSaturate(op) => self.visit_intrinsic_op(op),
            StatementData::OpFloor(op) => self.visit_intrinsic_op(op),
            StatementData::OpCeil(op) => self.visit_intrinsic_op(op),
            StatementData::OpClamp(op) => self.visit_intrinsic_op(op),
            StatementData::OpSelect(op) => self.visit_intrinsic_op(op),
            StatementData::OpFract(op) => self.visit_intrinsic_op(op),
            StatementData::OpFusedMulAdd(op) => self.visit_intrinsic_op(op),
            StatementData::OpTrunc(op) => self.visit_intrinsic_op(op),
            StatementData::OpSqrt(op) => self.visit_intrinsic_op(op),
            StatementData::OpInverseSqrt(op) => self.visit_intrinsic_op(op),
            StatementData::OpExp(op) => self.visit_intrinsic_op(op),
            StatementData::OpExp2(op) => self.visit_intrinsic_op(op),
            StatementData::OpLog(op) => self.visit_intrinsic_op(op),
            StatementData::OpLog2(op) => self.visit_intrinsic_op(op),
            StatementData::OpPowf(op) => self.visit_intrinsic_op(op),
            StatementData::OpStep(op) => self.visit_intrinsic_op(op),
            StatementData::OpSmoothStep(op) => self.visit_intrinsic_op(op),
            StatementData::OpCos(op) => self.visit_intrinsic_op(op),
            StatementData::OpAcos(op) => self.visit_intrinsic_op(op),
            StatementData::OpCosh(op) => self.visit_intrinsic_op(op),
            StatementData::OpAcosh(op) => self.visit_intrinsic_op(op),
            StatementData::OpSin(op) => self.visit_intrinsic_op(op),
            StatementData::OpAsin(op) => self.visit_intrinsic_op(op),
            StatementData::OpSinh(op) => self.visit_intrinsic_op(op),
            StatementData::OpAsinh(op) => self.visit_intrinsic_op(op),
            StatementData::OpTan(op) => self.visit_intrinsic_op(op),
            StatementData::OpAtan(op) => self.visit_intrinsic_op(op),
            StatementData::OpTanh(op) => self.visit_intrinsic_op(op),
            StatementData::OpAtanh(op) => self.visit_intrinsic_op(op),
            StatementData::OpToRadians(op) => self.visit_intrinsic_op(op),
            StatementData::OpToDegrees(op) => self.visit_intrinsic_op(op),
            StatementData::OpConvertToU32(op) => self.visit_intrinsic_op(op),
            StatementData::OpConvertToI32(op) => self.visit_intrinsic_op(op),
            StatementData::OpConvertToF32(op) => self.visit_intrinsic_op(op),
            StatementData::OpConvertToBool(op) => self.visit_intrinsic_op(op),
            StatementData::OpArrayLength(op) => self.visit_intrinsic_op(op),
            StatementData::OpCall(op) => self.visit_op_call(op),
        }
    }

    fn visit_assign(&mut self, op: &Assign) {
        // Assignment statements are not represented in the RVSDG, they are implicit in the data
        // flow. We instead redirect the tracker to the origin of the data that is being assigned.

        let input = self.resolve_value(op.value());

        self.input_state_tracker
            .insert_value(op.local_binding(), input);
    }

    fn visit_bind(&mut self, op: &Bind) {
        // Bind statements are not represented in the RVSDG, they are implicit in the data
        // flow. We instead redirect the tracker to the origin of the data that is being assigned.

        let input = self.resolve_value(op.value());

        self.input_state_tracker
            .insert_value(op.local_binding(), input);
    }

    fn visit_uninitialized(&mut self, _: &Uninitialized) {
        // Like assignment and bind statements, uninitialized statements are not represented in the
        // RVSDG. They also do not have an associated value, so we do not have to do anything here.
    }

    fn visit_intrinsic_op<T>(&mut self, op: &IntrinsicOp<T>)
    where
        T: Intrinsic + Clone,
        rvsdg::SimpleNode: From<rvsdg::IntrinsicNode<T>>,
    {
        let value_inputs: SmallVec<[ValueInput; 6]> = op
            .arguments()
            .iter()
            .map(|v| self.resolve_value(*v))
            .collect();

        let affects_state = op.intrinsic().affects_state();
        let state_origin = affects_state.then(|| self.state_origin);

        let node = self.rvsdg.add_intrinsic_op(
            self.region,
            op.intrinsic().clone(),
            value_inputs,
            state_origin,
        );

        if let Some(result) = op.maybe_result() {
            self.input_state_tracker
                .insert_value_node(self.cfg, result, node, 0);
        }

        if affects_state {
            self.state_origin = StateOrigin::Node(node);
        }
    }

    fn visit_op_call(&mut self, op: &OpCall) {
        let fn_input = self.input_state_tracker[Item::Function(op.callee())];
        let arg_inputs = op
            .arguments()
            .iter()
            .copied()
            .map(|v| self.resolve_value(v))
            .collect::<Vec<_>>();
        let node = self.rvsdg.add_op_call(
            self.module,
            self.region,
            fn_input,
            arg_inputs,
            self.state_origin,
        );

        if let Some(result) = op.maybe_result() {
            self.input_state_tracker
                .insert_value_node(self.cfg, result, node, 0);
        }

        self.state_origin = StateOrigin::Node(node);
    }

    /// Ensure that a value origin exists in the tracker for each value in `values`.
    ///
    /// Creates a "fallback" value for any value that was not already available in the tracker.
    fn ensure_value_origins(&mut self, values: &[LocalBinding]) {
        for value in values {
            if !self
                .input_state_tracker
                .state
                .contains_key(&InputState::Value(*value))
            {
                let ty = self.cfg[*value].ty();
                let producer = self.rvsdg.add_const_fallback(self.region, ty);

                self.input_state_tracker
                    .insert_value_node(self.cfg, *value, producer, 0);
            }
        }
    }

    fn connect_value_result(&mut self, result: u32, value: Value) {
        let input = self.resolve_value(value);

        self.rvsdg
            .reconnect_region_result(self.region, result, input.origin);
    }

    fn connect_item_result(&mut self, result: u32, item: Item) {
        let input = self.input_state_tracker[item];

        self.rvsdg
            .reconnect_region_result(self.region, result, input.origin);
    }

    fn resolve_value(&mut self, value: Value) -> ValueInput {
        match value {
            Value::Local(v) => self.input_state_tracker[v],
            Value::InlineConst(c) => self.resolve_inline_const(c),
        }
    }

    fn resolve_inline_const(&mut self, c: InlineConst) -> ValueInput {
        let (ty, producer) = match c {
            InlineConst::U32(v) => (TY_U32, self.rvsdg.add_const_u32(self.region, v)),
            InlineConst::I32(v) => (TY_I32, self.rvsdg.add_const_i32(self.region, v)),
            InlineConst::Discriminant(v) => {
                (v.ty(), self.rvsdg.add_const_discriminant(self.region, v))
            }
            InlineConst::F32(v) => (
                TY_F32,
                self.rvsdg.add_const_f32(self.region, v.into_inner()),
            ),
            InlineConst::Bool(v) => (TY_BOOL, self.rvsdg.add_const_bool(self.region, v)),
            InlineConst::Ptr(ptr) => {
                // We don't add Ptr nodes to the RVSDG. Instead, the root-identifiers are function
                // node dependency inputs. These are already made available as pointer-type region
                // arguments in the function node's body region, so we can simply resolve these
                // values here.

                return self.resolve_root_identifier(ptr.root_identifier());
            }
        };

        ValueInput {
            ty,
            origin: ValueOrigin::Output {
                producer,
                output: 0,
            },
        }
    }

    fn resolve_root_identifier(&self, root_identifier: RootIdentifier) -> ValueInput {
        match root_identifier {
            RootIdentifier::Uniform(b) => self.input_state_tracker[Item::UniformBinding(b)],
            RootIdentifier::Storage(b) => self.input_state_tracker[Item::StorageBinding(b)],
            RootIdentifier::Workgroup(b) => self.input_state_tracker[Item::WorkgroupBinding(b)],
            RootIdentifier::Constant(c) => self.input_state_tracker[Item::Constant(c)],
        }
    }

    fn subregion_builder(
        &mut self,
        region: Region,
        input_state_tracker: InputStateTracker,
    ) -> RegionBuilder<'_> {
        RegionBuilder {
            region,
            module: self.module,
            control_tree: self.control_tree,
            cfg: self.cfg,
            item_dependencies: self.item_dependencies,
            demand: self.demand,
            state_use: self.state_use,
            rvsdg: &mut self.rvsdg,
            input_state_tracker,
            state_origin: StateOrigin::Argument,
        }
    }
}

fn build_body(
    into: Region,
    function: Function,
    module: &mut Module,
    cfg: &mut Cfg,
    rvsdg: &mut Rvsdg,
    input_state_tracker: InputStateTracker,
) {
    restructure_exit(cfg, function);

    let reentry_edges = restructure_loops(cfg, function);
    let branch_info = restructure_branches(cfg, function, &reentry_edges);

    let control_tree = ControlTree::generate(&cfg, function, &reentry_edges, &branch_info);

    let item_dependencies = annotate_item_dependencies(&control_tree, &cfg);
    let (read, write) = annotate_read_write(&control_tree, &cfg);
    let demand = annotate_demand(&control_tree, &read, &write);
    let state_use = annotate_state_use(&control_tree, &cfg);

    let mut region_builder = RegionBuilder {
        region: into,
        module,
        control_tree: &control_tree,
        cfg: &cfg,
        item_dependencies: &item_dependencies,
        demand: &demand,
        state_use: &state_use,
        rvsdg,
        input_state_tracker,
        state_origin: StateOrigin::Argument,
    };

    // Ensure value origins are available for every value demanded by the function-body, including
    // uninitialized values (by adding "fallback" values).
    region_builder.ensure_value_origins(demand.get(control_tree.root()));

    region_builder.visit_node_expect_linear(control_tree.root(), &[]);
}

fn add_item(
    item: Item,
    module: &mut Module,
    cfg: &mut Cfg,
    item_dependencies: &ItemDependencies,
    rvsdg: &mut Rvsdg,
    visited: &mut FxHashSet<Item>,
    item_node: &mut FxHashMap<Item, Node>,
) {
    if visited.insert(item) {
        let node = match item {
            Item::UniformBinding(binding) => rvsdg.register_uniform_binding(module, binding),
            Item::StorageBinding(binding) => rvsdg.register_storage_binding(module, binding),
            Item::WorkgroupBinding(binding) => rvsdg.register_workgroup_binding(module, binding),
            Item::Constant(v) => rvsdg.register_constant(module, v),
            Item::Function(function) => {
                let mut input_state_tracker = InputStateTracker::new();

                let (node, region) = if let Some(deps) = item_dependencies.get(&item) {
                    for dep in deps {
                        add_item(
                            *dep,
                            module,
                            cfg,
                            item_dependencies,
                            rvsdg,
                            visited,
                            item_node,
                        );

                        input_state_tracker.insert_item_arg(*dep, dep.ty(module));
                    }

                    let deps = deps.iter().map(|dep| item_node.get(dep).unwrap()).copied();

                    rvsdg.register_function(module, function, deps)
                } else {
                    rvsdg.register_function(module, function, [])
                };

                for param in cfg[function].argument_values() {
                    input_state_tracker.insert_value_arg(cfg, *param);
                }

                build_body(region, function, module, cfg, rvsdg, input_state_tracker);

                node
            }
        };

        item_node.insert(item, node);
    }
}

pub fn cfg_to_rvsdg(module: &mut Module, cfg: &mut Cfg) -> Rvsdg {
    let mut rvsdg = Rvsdg::new(module.ty.clone());
    let mut visited = FxHashSet::default();
    let mut item_node = FxHashMap::default();

    let unreachable_functions = eliminate_unreachable_terminators(cfg);

    for (entry_point, _) in module.entry_points.iter() {
        assert!(
            !unreachable_functions.contains(&entry_point),
            "shader entry point `{}` has an unreachable entry block",
            entry_point.name
        );
    }

    let item_dependencies = item_dependencies(cfg);

    for item in item_dependencies.keys() {
        if let Item::Function(function) = item {
            if unreachable_functions.contains(function) {
                continue;
            }
        }

        add_item(
            *item,
            module,
            cfg,
            &item_dependencies,
            &mut rvsdg,
            &mut visited,
            &mut item_node,
        );
    }

    rvsdg
}

#[cfg(test)]
mod tests {
    use std::iter;

    use super::*;
    use crate::cfg::BlockPosition;
    use crate::ty::{TY_DUMMY, TY_PREDICATE, TypeKind};
    use crate::{BinaryOperator, FnArg, FnSig, Function, Symbol};

    #[test]
    fn test_unreachable_call_elimination() {
        let mut module = Module::new(Symbol::from_ref("test_module"));
        let impossible = Function {
            name: Symbol::from_ref("impossible"),
            module: module.name,
        };
        let indirect = Function {
            name: Symbol::from_ref("indirect"),
            module: module.name,
        };
        let caller = Function {
            name: Symbol::from_ref("caller"),
            module: module.name,
        };
        let live = Function {
            name: Symbol::from_ref("live"),
            module: module.name,
        };

        module.fn_sigs.register(
            impossible,
            FnSig {
                name: impossible.name,
                ty: TY_DUMMY,
                args: vec![],
                ret_ty: None,
            },
        );
        module.fn_sigs.register(
            indirect,
            FnSig {
                name: indirect.name,
                ty: TY_DUMMY,
                args: vec![FnArg {
                    ty: TY_BOOL,
                    shader_io_binding: None,
                }],
                ret_ty: None,
            },
        );
        module.fn_sigs.register(
            caller,
            FnSig {
                name: caller.name,
                ty: TY_DUMMY,
                args: vec![FnArg {
                    ty: TY_BOOL,
                    shader_io_binding: None,
                }],
                ret_ty: None,
            },
        );
        module.fn_sigs.register(
            live,
            FnSig {
                name: live.name,
                ty: module.ty.register(TypeKind::Function(live)),
                args: vec![],
                ret_ty: None,
            },
        );

        let mut cfg = Cfg::new(module.ty.clone());

        let impossible_entry_bb = cfg.register_function(&module, impossible).entry_block();
        cfg.set_terminator(impossible_entry_bb, Terminator::Unreachable);

        let body = cfg.register_function(&module, indirect);
        let indirect_entry_bb = body.entry_block();
        let condition = body.argument_values()[0];
        let indirect_first_bb = cfg.add_basic_block(indirect);
        let indirect_second_bb = cfg.add_basic_block(indirect);
        cfg.set_terminator(
            indirect_entry_bb,
            Terminator::branch_bool(condition, indirect_first_bb, indirect_second_bb),
        );
        cfg.add_stmt_op_call(
            indirect_first_bb,
            BlockPosition::Append,
            impossible,
            None,
            [],
        );
        cfg.set_terminator(indirect_first_bb, Terminator::return_void());
        cfg.add_stmt_op_call(
            indirect_second_bb,
            BlockPosition::Append,
            impossible,
            None,
            [],
        );
        cfg.set_terminator(indirect_second_bb, Terminator::return_void());

        let body = cfg.register_function(&module, caller);
        let caller_entry_bb = body.entry_block();
        let condition = body.argument_values()[0];
        let caller_bad_bb = cfg.add_basic_block(caller);
        let caller_good_bb = cfg.add_basic_block(caller);
        let caller_disconnected_bb = cfg.add_basic_block(caller);
        cfg.set_terminator(
            caller_entry_bb,
            Terminator::branch_bool(condition, caller_bad_bb, caller_good_bb),
        );
        cfg.add_stmt_op_call(
            caller_bad_bb,
            BlockPosition::Append,
            indirect,
            None,
            [condition.into()],
        );
        cfg.set_terminator(
            caller_bad_bb,
            Terminator::branch_single(caller_disconnected_bb),
        );
        cfg.add_stmt_op_call(caller_good_bb, BlockPosition::Append, live, None, []);
        cfg.set_terminator(caller_good_bb, Terminator::return_void());

        // This cycle becomes disconnected when `caller_bad_bb` is removed. Its unregistered callee must
        // never be visited during dependency collection or conversion.
        cfg.add_stmt_op_call(
            caller_disconnected_bb,
            BlockPosition::Append,
            Function {
                name: Symbol::from_ref("disconnected_callee"),
                module: module.name,
            },
            None,
            [],
        );
        cfg.set_terminator(
            caller_disconnected_bb,
            Terminator::branch_single(caller_disconnected_bb),
        );

        let live_entry_bb = cfg.register_function(&module, live).entry_block();
        cfg.set_terminator(live_entry_bb, Terminator::return_void());

        let actual = cfg_to_rvsdg(&mut module, &mut cfg);

        assert!(actual.get_function_node(impossible).is_none());
        assert!(actual.get_function_node(indirect).is_none());
        assert!(actual.get_function_node(caller).is_some());
        assert!(actual.get_function_node(live).is_some());
        assert!(matches!(
            cfg[impossible_entry_bb].terminator(),
            Terminator::Unreachable
        ));
        assert!(matches!(
            cfg[indirect_entry_bb].terminator(),
            Terminator::Unreachable
        ));
        assert!(!cfg[caller].basic_blocks().contains(&caller_bad_bb));
        assert!(!cfg[caller].basic_blocks().contains(&caller_disconnected_bb));
        assert!(matches!(
            &cfg[*cfg[caller_good_bb].statements().first().unwrap()],
            StatementData::OpCall(call) if call.callee() == live
        ));
    }

    #[test]
    fn test_single_bb() {
        let mut module = Module::new(Symbol::from_ref(""));
        let function = Function {
            name: Symbol::from_ref(""),
            module: Symbol::from_ref(""),
        };

        module.fn_sigs.register(
            function,
            FnSig {
                name: Default::default(),
                ty: TY_DUMMY,
                args: vec![
                    FnArg {
                        ty: TY_U32,
                        shader_io_binding: None,
                    },
                    FnArg {
                        ty: TY_U32,
                        shader_io_binding: None,
                    },
                ],
                ret_ty: Some(TY_U32),
            },
        );

        let mut cfg = Cfg::new(module.ty.clone());

        let body = cfg.register_function(&module, function);

        let bb = body.entry_block();

        let a0 = body.argument_values()[0];
        let a1 = body.argument_values()[1];

        let (_, l0) = cfg.add_stmt_op_binary(
            bb,
            BlockPosition::Append,
            BinaryOperator::Add,
            a0.into(),
            5u32.into(),
        );
        let (_, l1) = cfg.add_stmt_op_binary(
            bb,
            BlockPosition::Append,
            BinaryOperator::Add,
            l0.into(),
            a1.into(),
        );

        cfg.set_terminator(bb, Terminator::return_value(l1.into()));

        let actual = cfg_to_rvsdg(&mut module, &mut cfg);

        let mut expected = Rvsdg::new(module.ty.clone());

        let (_, region) = expected.register_function(&module, function, iter::empty());

        let node_0 = expected.add_const_u32(region, 5);

        let node_1 = expected.add_op_binary(
            region,
            BinaryOperator::Add,
            ValueInput::argument(TY_U32, 0),
            ValueInput::output(TY_U32, node_0, 0),
        );

        let node_2 = expected.add_op_binary(
            region,
            BinaryOperator::Add,
            ValueInput::output(TY_U32, node_1, 0),
            ValueInput::argument(TY_U32, 1),
        );

        expected.reconnect_region_result(
            region,
            0,
            ValueOrigin::Output {
                producer: node_2,
                output: 0,
            },
        );

        dbg!(&actual);
        dbg!(&expected);

        assert_eq!(actual, expected);
    }

    #[test]
    fn test_simple_branch() {
        let mut module = Module::new(Symbol::from_ref(""));
        let function = Function {
            name: Symbol::from_ref(""),
            module: Symbol::from_ref(""),
        };

        module.fn_sigs.register(
            function,
            FnSig {
                name: Default::default(),
                ty: TY_DUMMY,
                args: vec![
                    FnArg {
                        ty: TY_U32,
                        shader_io_binding: None,
                    },
                    FnArg {
                        ty: TY_U32,
                        shader_io_binding: None,
                    },
                ],
                ret_ty: Some(TY_U32),
            },
        );

        let mut cfg = Cfg::new(module.ty.clone());

        let body = cfg.register_function(&module, function);

        let a0 = body.argument_values()[0];
        let a1 = body.argument_values()[1];

        let bb0 = body.entry_block();
        let bb1 = cfg.add_basic_block(function);
        let bb2 = cfg.add_basic_block(function);
        let bb3 = cfg.add_basic_block(function);

        // BB0
        let (_, res) = cfg.add_stmt_uninitialized(bb0, BlockPosition::Append, TY_U32);
        cfg.set_terminator(bb0, Terminator::branch_u32(a0, [bb1, bb2]));

        // BB1
        let (_, add_res) = cfg.add_stmt_op_binary(
            bb1,
            BlockPosition::Append,
            BinaryOperator::Add,
            a1.into(),
            1u32.into(),
        );
        cfg.add_stmt_assign(bb1, BlockPosition::Append, res, add_res.into());
        cfg.set_terminator(bb1, Terminator::branch_single(bb3));

        // BB2
        cfg.add_stmt_assign(bb2, BlockPosition::Append, res, 0u32.into());
        cfg.set_terminator(bb2, Terminator::branch_single(bb3));

        // BB3
        cfg.set_terminator(bb3, Terminator::return_value(res.into()));

        let actual = cfg_to_rvsdg(&mut module, &mut cfg);

        let mut expected = Rvsdg::new(module.ty.clone());

        let (_, region) = expected.register_function(&module, function, iter::empty());

        let predicate_node = expected.add_op_case_to_branch_selector(
            region,
            ValueInput::argument(TY_U32, 0),
            Int::U32,
            [BranchCase::from(0u32)],
        );
        let switch_node = expected.add_switch(
            region,
            vec![
                ValueInput::output(TY_PREDICATE, predicate_node, 0),
                ValueInput::argument(TY_U32, 1),
            ],
            vec![ValueOutput::new(TY_U32)],
            None,
        );

        expected.reconnect_region_result(
            region,
            0,
            ValueOrigin::Output {
                producer: switch_node,
                output: 0,
            },
        );

        let branch_0 = expected.add_switch_branch(switch_node);

        let branch_0_added_value_node = expected.add_const_u32(branch_0, 1);
        let branch_0_add_node = expected.add_op_binary(
            branch_0,
            BinaryOperator::Add,
            ValueInput::argument(TY_U32, 0),
            ValueInput::output(TY_U32, branch_0_added_value_node, 0),
        );

        expected.reconnect_region_result(
            branch_0,
            0,
            ValueOrigin::Output {
                producer: branch_0_add_node,
                output: 0,
            },
        );

        let branch_1 = expected.add_switch_branch(switch_node);

        let branch_1_const_node = expected.add_const_u32(branch_1, 0);

        expected.reconnect_region_result(
            branch_1,
            0,
            ValueOrigin::Output {
                producer: branch_1_const_node,
                output: 0,
            },
        );

        dbg!(&actual);
        dbg!(&expected);

        assert_eq!(actual, expected);
    }

    #[test]
    fn test_simple_loop() {
        let mut module = Module::new(Symbol::from_ref(""));
        let function = Function {
            name: Symbol::from_ref(""),
            module: Symbol::from_ref(""),
        };

        module.fn_sigs.register(
            function,
            FnSig {
                name: Default::default(),
                ty: TY_DUMMY,
                args: vec![FnArg {
                    ty: TY_U32,
                    shader_io_binding: None,
                }],
                ret_ty: Some(TY_U32),
            },
        );

        let mut cfg = Cfg::new(module.ty.clone());

        let body = cfg.register_function(&module, function);

        let a0 = body.argument_values()[0];

        let bb0 = body.entry_block();
        let bb1 = cfg.add_basic_block(function);

        // BB0
        let (_, add_res) = cfg.add_stmt_op_binary(
            bb0,
            BlockPosition::Append,
            BinaryOperator::Add,
            a0.into(),
            1u32.into(),
        );
        cfg.add_stmt_assign(bb0, BlockPosition::Append, a0, add_res.into());
        let (_, cmp) = cfg.add_stmt_op_binary(
            bb0,
            BlockPosition::Append,
            BinaryOperator::Gt,
            a0.into(),
            10u32.into(),
        );
        cfg.set_terminator(bb0, Terminator::branch_bool(cmp, bb0, bb1));

        // BB1
        cfg.set_terminator(bb1, Terminator::return_value(a0.into()));

        let actual = cfg_to_rvsdg(&mut module, &mut cfg);

        let mut expected = Rvsdg::new(module.ty.clone());

        let (_, region) = expected.register_function(&module, function, iter::empty());

        let (loop_node, loop_region) =
            expected.add_loop(region, vec![ValueInput::argument(TY_U32, 0)], None);

        let added_value_node = expected.add_const_u32(loop_region, 1);
        let add_node = expected.add_op_binary(
            loop_region,
            BinaryOperator::Add,
            ValueInput::argument(TY_U32, 0),
            ValueInput::output(TY_U32, added_value_node, 0),
        );
        let compare_value_node = expected.add_const_u32(loop_region, 10);
        let cmp_node = expected.add_op_binary(
            loop_region,
            BinaryOperator::Gt,
            ValueInput::output(TY_U32, add_node, 0),
            ValueInput::output(TY_U32, compare_value_node, 0),
        );

        expected.reconnect_region_result(
            loop_region,
            0,
            ValueOrigin::Output {
                producer: cmp_node,
                output: 0,
            },
        );
        expected.reconnect_region_result(
            loop_region,
            1,
            ValueOrigin::Output {
                producer: add_node,
                output: 0,
            },
        );

        expected.reconnect_region_result(
            region,
            0,
            ValueOrigin::Output {
                producer: loop_node,
                output: 0,
            },
        );

        dbg!(&actual);
        dbg!(&expected);

        assert_eq!(actual, expected);
    }

    #[test]
    fn test_stateful() {
        let mut module = Module::new(Symbol::from_ref(""));
        let function = Function {
            name: Symbol::from_ref(""),
            module: Symbol::from_ref(""),
        };

        module.fn_sigs.register(
            function,
            FnSig {
                name: Default::default(),
                ty: TY_DUMMY,
                args: vec![
                    FnArg {
                        ty: module.ty.register(TypeKind::Ptr(TY_U32)),
                        shader_io_binding: None,
                    },
                    FnArg {
                        ty: TY_U32,
                        shader_io_binding: None,
                    },
                ],
                ret_ty: None,
            },
        );

        let mut cfg = Cfg::new(module.ty.clone());

        let body = cfg.register_function(&module, function);

        let a0 = body.argument_values()[0];
        let a1 = body.argument_values()[1];

        let bb = body.entry_block();

        let (_, loaded_value) = cfg.add_stmt_op_load(bb, BlockPosition::Append, a0.into());
        let (_, summed_value) = cfg.add_stmt_op_binary(
            bb,
            BlockPosition::Append,
            BinaryOperator::Add,
            loaded_value.into(),
            a1.into(),
        );
        cfg.add_stmt_op_store(bb, BlockPosition::Append, a0.into(), summed_value.into());
        cfg.set_terminator(bb, Terminator::return_void());

        let actual = cfg_to_rvsdg(&mut module, &mut cfg);

        let mut expected = Rvsdg::new(module.ty.clone());

        let (_, region) = expected.register_function(&module, function, iter::empty());

        let load_node = expected.add_op_load(
            region,
            ValueInput::argument(module.ty.register(TypeKind::Ptr(TY_U32)), 0),
            StateOrigin::Argument,
        );
        let add_node = expected.add_op_binary(
            region,
            BinaryOperator::Add,
            ValueInput::output(TY_U32, load_node, 0),
            ValueInput::argument(TY_U32, 1),
        );
        expected.add_op_store(
            region,
            ValueInput::argument(module.ty.register(TypeKind::Ptr(TY_U32)), 0),
            ValueInput::output(TY_U32, add_node, 0),
            StateOrigin::Node(load_node),
        );

        dbg!(&actual);
        dbg!(&expected);

        assert_eq!(actual, expected);
    }
}
