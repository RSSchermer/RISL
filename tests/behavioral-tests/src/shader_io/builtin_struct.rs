#![cfg(feature = "test_shader_io_builtin_struct")]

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

    #[resource(group = 0, binding = 0)]
    static RESULT: StorageMut<[[u32; 4]]>;

    #[shader_io]
    struct Input {
        #[builtin(global_invocation_id)]
        id: vec3_u32,
        #[builtin(local_invocation_index)]
        local_index: u32,
    }

    #[compute]
    #[workgroup_size(x = 2, y = 2, z = 2)]
    fn main(input: Input) {
        let id = input.id;
        let index = id.0 + id.1 * 4 + id.2 * 4 * 2;

        unsafe {
            *RESULT.as_mut_unchecked().get_unchecked_mut(index as usize) =
                [id.0, id.1, id.2, input.local_index];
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

    // Workgroup size (2, 2, 2) and dispatch size (2, 1, 1) give a (4, 2, 2) invocation grid.
    let result_buffer: Buffer<[[u32; 4]], _> = device.create_buffer(
        vec![[u32::MAX; 4]; 16],
        Usages::storage_binding().and_copy_src(),
    );
    let readback_buffer: Buffer<[[u32; 4]], _> =
        device.create_buffer(vec![[u32::MAX; 4]; 16], Usages::map_read().and_copy_dst());

    let bind_group = device.create_bind_group(
        &bind_group_layout,
        ResultResources {
            result: result_buffer.storage::<ReadWrite>(),
        },
    );

    let command_buffer = device
        .create_command_encoder()
        .begin_compute_pass()
        .set_pipeline(&pipeline)
        .set_bind_groups(&bind_group)
        .dispatch_workgroups(DispatchWorkgroups {
            count_x: 2,
            count_y: 1,
            count_z: 1,
        })
        .end()
        .copy_buffer_to_buffer_slice(result_buffer.view(), readback_buffer.view())
        .finish();

    queue.submit(command_buffer);

    readback_buffer.map_read().await?;
    let result = readback_buffer.mapped().to_vec();
    readback_buffer.unmap();

    let expected = [
        [0, 0, 0, 0],
        [1, 0, 0, 1],
        [2, 0, 0, 0],
        [3, 0, 0, 1],
        [0, 1, 0, 2],
        [1, 1, 0, 3],
        [2, 1, 0, 2],
        [3, 1, 0, 3],
        [0, 0, 1, 4],
        [1, 0, 1, 5],
        [2, 0, 1, 4],
        [3, 0, 1, 5],
        [0, 1, 1, 6],
        [1, 1, 1, 7],
        [2, 1, 1, 6],
        [3, 1, 1, 7],
    ];

    assert_eq!(result, expected);

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run()).unwrap();
}
