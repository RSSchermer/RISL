#![cfg(feature = "test_resource_wrapper_aliases")]

use std::error::Error;

use empa::access_mode::{Read, ReadWrite};
use empa::buffer::{Buffer, Storage, Uniform, Usages};
use empa::command::{CommandEncoder, DispatchWorkgroups, ResourceBindingCommandEncoder};
use empa::compute_pipeline::{ComputePipelineDescriptorBuilder, ComputeStageBuilder};
use empa::resource_binding::Resources;
use risl::prelude::*;

#[derive(Resources)]
struct TestResources<'a> {
    #[resource(binding = 0, visibility = "COMPUTE")]
    aliased_uniform: Uniform<'a, u32>,
    #[resource(binding = 1, visibility = "COMPUTE")]
    renamed_uniform: Uniform<'a, u32>,
    #[resource(binding = 2, visibility = "COMPUTE")]
    aliased_storage: Storage<'a, [u32], Read>,
    #[resource(binding = 3, visibility = "COMPUTE")]
    renamed_storage: Storage<'a, [u32], Read>,
    #[resource(binding = 4, visibility = "COMPUTE")]
    aliased_storage_mut: Storage<'a, [u32], ReadWrite>,
    #[resource(binding = 5, visibility = "COMPUTE")]
    renamed_storage_mut: Storage<'a, [u32], ReadWrite>,
}

type TestLayout = <TestResources<'static> as Resources>::Layout;

#[shader_module]
mod shader {
    use risl::prelude::*;
    use risl::resource::{Storage as InputBinding, StorageMut as Uniform, Uniform as ValueBinding};

    type UniformAlias = risl::resource::Uniform<u32>;
    type StorageAlias<T: ?Sized> = risl::resource::Storage<T>;
    type StorageMutAlias<T: ?Sized> = risl::resource::StorageMut<T>;

    trait ResourceTypes {
        type Value;
    }

    struct Bindings;

    impl ResourceTypes for Bindings {
        type Value = UniformAlias;
    }

    #[resource(group = 0, binding = 0)]
    static ALIASED_UNIFORM: <Bindings as ResourceTypes>::Value;
    #[resource(group = 0, binding = 1)]
    static RENAMED_UNIFORM: ValueBinding<u32>;
    #[resource(group = 0, binding = 2)]
    static ALIASED_STORAGE: StorageAlias<[u32]>;
    #[resource(group = 0, binding = 3)]
    static RENAMED_STORAGE: InputBinding<[u32]>;
    #[resource(group = 0, binding = 4)]
    static ALIASED_STORAGE_MUT: StorageMutAlias<[u32]>;
    #[resource(group = 0, binding = 5)]
    static RENAMED_STORAGE_MUT: Uniform<[u32]>;

    #[compute]
    fn main() {
        unsafe {
            *ALIASED_STORAGE_MUT.as_mut_unchecked().get_unchecked_mut(0) =
                *ALIASED_STORAGE.as_ref().get_unchecked(0) + *ALIASED_UNIFORM;
            *RENAMED_STORAGE_MUT.as_mut_unchecked().get_unchecked_mut(0) =
                *RENAMED_STORAGE.as_ref().get_unchecked(0) + *RENAMED_UNIFORM;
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
    let bind_group_layout = device.create_bind_group_layout::<TestLayout>();
    let pipeline_layout = device.create_pipeline_layout(&bind_group_layout);
    let pipeline = device
        .create_compute_pipeline(
            &ComputePipelineDescriptorBuilder::begin()
                .layout(&pipeline_layout)
                .compute(ComputeStageBuilder::begin(&shader_module, "main").finish())
                .finish(),
        )
        .await;

    let aliased_uniform: Buffer<u32, _> = device.create_buffer(7u32, Usages::uniform_binding());
    let renamed_uniform: Buffer<u32, _> = device.create_buffer(11u32, Usages::uniform_binding());
    let aliased_storage: Buffer<[u32], _> =
        device.create_buffer(vec![13u32], Usages::storage_binding());
    let renamed_storage: Buffer<[u32], _> =
        device.create_buffer(vec![17u32], Usages::storage_binding());
    let aliased_storage_mut: Buffer<[u32], _> =
        device.create_buffer(vec![0u32], Usages::storage_binding().and_copy_src());
    let renamed_storage_mut: Buffer<[u32], _> =
        device.create_buffer(vec![0u32], Usages::storage_binding().and_copy_src());
    let aliased_readback: Buffer<[u32], _> =
        device.create_buffer(vec![0u32], Usages::map_read().and_copy_dst());
    let renamed_readback: Buffer<[u32], _> =
        device.create_buffer(vec![0u32], Usages::map_read().and_copy_dst());

    let bind_group = device.create_bind_group(
        &bind_group_layout,
        TestResources {
            aliased_uniform: aliased_uniform.uniform(),
            renamed_uniform: renamed_uniform.uniform(),
            aliased_storage: aliased_storage.storage::<Read>(),
            renamed_storage: renamed_storage.storage::<Read>(),
            aliased_storage_mut: aliased_storage_mut.storage::<ReadWrite>(),
            renamed_storage_mut: renamed_storage_mut.storage::<ReadWrite>(),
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
        .copy_buffer_to_buffer_slice(aliased_storage_mut.view(), aliased_readback.view())
        .copy_buffer_to_buffer_slice(renamed_storage_mut.view(), renamed_readback.view())
        .finish();

    queue.submit(command_buffer);

    aliased_readback.map_read().await?;
    assert_eq!(&*aliased_readback.mapped(), &[20]);
    aliased_readback.unmap();
    renamed_readback.map_read().await?;
    assert_eq!(&*renamed_readback.mapped(), &[28]);
    renamed_readback.unmap();

    Ok(())
}

#[test]
fn test() {
    pollster::block_on(run()).unwrap();
}
