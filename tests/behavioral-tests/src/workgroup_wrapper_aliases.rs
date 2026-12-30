#![cfg(feature = "test_workgroup_wrapper_aliases")]

use std::error::Error;

use empa::access_mode::ReadWrite;
use empa::buffer::{Buffer, Storage, Usages};
use empa::command::{CommandEncoder, DispatchWorkgroups, ResourceBindingCommandEncoder};
use empa::compute_pipeline::{ComputePipelineDescriptorBuilder, ComputeStageBuilder};
use empa::resource_binding::Resources;
use risl::prelude::*;

#[derive(Resources)]
struct ResultResources<'a> {
    #[resource(binding = 0, visibility = "COMPUTE")]
    result: Storage<'a, [[u32; 4]], ReadWrite>,
}

type ResultLayout = <ResultResources<'static> as Resources>::Layout;

#[shader_module]
mod shader {
    use risl::prelude::*;
    use risl::workgroup::Workgroup as Shared;

    type WorkgroupAlias = Workgroup<u32>;

    trait WorkgroupTypes {
        type Value;
    }

    impl WorkgroupTypes for () {
        type Value = WorkgroupAlias;
    }

    #[workgroup_shared]
    static DIRECT: Workgroup<u32>;
    #[workgroup_shared]
    static ALIASED: WorkgroupAlias;
    #[workgroup_shared]
    static RENAMED: Shared<u32>;
    #[workgroup_shared]
    static PROJECTED: <() as WorkgroupTypes>::Value;

    #[resource(group = 0, binding = 0)]
    static RESULT: StorageMut<[[u32; 4]]>;

    #[compute]
    fn main() {
        unsafe {
            *RESULT.as_mut_unchecked().get_unchecked_mut(0) = [
                *DIRECT.as_ref_unchecked(),
                *ALIASED.as_ref_unchecked(),
                *RENAMED.as_ref_unchecked(),
                *PROJECTED.as_ref_unchecked(),
            ];

            *DIRECT.as_mut_unchecked() = 7;
            *ALIASED.as_mut_unchecked() = 11;
            *RENAMED.as_mut_unchecked() = 13;
            *PROJECTED.as_mut_unchecked() = 17;

            *RESULT.as_mut_unchecked().get_unchecked_mut(1) = [
                *DIRECT.as_ref_unchecked(),
                *ALIASED.as_ref_unchecked(),
                *RENAMED.as_ref_unchecked(),
                *PROJECTED.as_ref_unchecked(),
            ];
        }
    }
}

async fn run() -> Result<(), Box<dyn Error>> {
    let instance = empa::native::Instance::default();
    let adapter = instance.get_adapter(Default::default())?;
    let device = adapter
        .request_device(&empa::device::DeviceDescriptor::default())
        .await?;
    let queue = device.queue();

    let source = empa::shader_module::shader_risl!(shader);
    let shader_module = device.create_shader_module(&source);
    let bind_group_layout = device.create_bind_group_layout::<ResultLayout>();
    let pipeline_layout = device.create_pipeline_layout(&bind_group_layout);
    let pipeline = device
        .create_compute_pipeline(
            &ComputePipelineDescriptorBuilder::begin()
                .layout(&pipeline_layout)
                .compute(ComputeStageBuilder::begin(&shader_module, "main").finish())
                .finish(),
        )
        .await;

    let result: Buffer<[[u32; 4]], _> = device.create_buffer(
        vec![[u32::MAX; 4]; 2],
        Usages::storage_binding().and_copy_src(),
    );
    let readback: Buffer<[[u32; 4]], _> =
        device.create_buffer(vec![[u32::MAX; 4]; 2], Usages::map_read().and_copy_dst());
    let bind_group = device.create_bind_group(
        &bind_group_layout,
        ResultResources {
            result: result.storage::<ReadWrite>(),
        },
    );

    let command_buffer = device
        .create_command_encoder()
        .begin_compute_pass()
        .set_pipeline(&pipeline)
        .set_bind_groups(&bind_group)
        .dispatch_workgroups(DispatchWorkgroups {
            count_x: 1,
            count_y: 1,
            count_z: 1,
        })
        .end()
        .copy_buffer_to_buffer_slice(result.view(), readback.view())
        .finish();

    queue.submit(command_buffer);

    readback.map_read().await?;
    assert_eq!(&*readback.mapped(), &[[0, 0, 0, 0], [7, 11, 13, 17]]);
    readback.unmap();

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run()).unwrap();
}
