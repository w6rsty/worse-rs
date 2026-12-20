//! Vulkan tests for custom resource managers and deferred release.
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};
use worse_render::{Device, DeviceError, ImageCreateFlags, ReleaseBatch, ResourceManagerSet, ResourceManagers};
use worse_rhi::{
    self as rhi,
    core::{self, ImageDescriptor, ImageDescriptorKind, ImageUsageFlags, PixelFormat},
    descriptor::{DescriptorError, DescriptorHandle, DescriptorIndex, ImageViewList, RetiredDescriptor},
    traits,
};

fn create_test_device<Managers: ResourceManagerSet>(
    build_resource_managers: impl FnOnce(&core::Device) -> Result<Managers, DeviceError>,
) -> Device<Managers> {
    // Concurrent Vulkan instance creation can return VK_INCOMPLETE on the test machine.
    // Serialize setup only. Each test still exercises its own device concurrently.
    static DEVICE_SETUP: Mutex<()> = Mutex::new(());
    let _setup_guard = DEVICE_SETUP.lock().unwrap();
    Device::with_resource_managers(
        core::InstanceCreateOptions::default().enable_debug(true),
        Default::default(),
        build_resource_managers,
    )
    .unwrap()
}

#[derive(Default)]
struct ReleaseCounts {
    recycled_slots: AtomicUsize,
    destroyed_heaps: AtomicUsize,
    freed_images: AtomicUsize,
    freed_buffers: AtomicUsize,
    queued_batches: AtomicUsize,
}

struct TrackingResourceAllocator {
    counts: Arc<ReleaseCounts>,
}

struct TrackingDescriptorAllocator {
    counts: Arc<ReleaseCounts>,
    allocator: rhi::DescriptorAllocator,
}

impl traits::DescriptorAllocator for TrackingDescriptorAllocator {
    fn heap_binding(&self) -> core::DescriptorHeapBinding {
        self.allocator.heap_binding()
    }

    fn allocate_image_descriptor(
        &self,
        views: &mut ImageViewList,
        image: &core::Image,
        view_desc: &core::ImageViewDescriptor,
        descriptor_kind: ImageDescriptorKind,
    ) -> Result<DescriptorHandle, DescriptorError> {
        self.allocator
            .allocate_image_descriptor(views, image, view_desc, descriptor_kind)
    }

    fn descriptor_index(&self, handle: DescriptorHandle) -> Result<DescriptorIndex, DescriptorError> {
        self.allocator.descriptor_index(handle)
    }

    fn retire(
        &self,
        views: &mut ImageViewList,
        handle: DescriptorHandle,
    ) -> Result<RetiredDescriptor, DescriptorError> {
        self.allocator.retire(views, handle)
    }

    fn retire_all(&self, views: &mut ImageViewList, on_retire: impl FnMut(RetiredDescriptor)) {
        self.allocator.retire_all(views, on_retire);
    }

    fn recycle_slot(&self, retired: RetiredDescriptor) {
        self.counts.recycled_slots.fetch_add(1, Ordering::Relaxed);
        self.allocator.recycle_slot(retired);
    }

    fn destroy(self, device: &core::Device) {
        self.counts.destroyed_heaps.fetch_add(1, Ordering::Relaxed);
        self.allocator.destroy(device);
    }
}

impl traits::ImageAllocator for TrackingResourceAllocator {
    fn allocate(
        &self,
        device: &core::Device,
        image_desc: &ImageDescriptor,
        placement: Option<rhi::ImagePlacement<'_>>,
        label: &str,
    ) -> Result<rhi::ImageAllocation, core::ImageError> {
        rhi::ImageAllocator.allocate(device, image_desc, placement, label)
    }

    fn free(&self, device: &core::Device, allocation: rhi::ImageAllocation) {
        self.counts.freed_images.fetch_add(1, Ordering::Relaxed);
        allocation.destroy(device);
    }
}

impl traits::BufferAllocator for TrackingResourceAllocator {
    fn allocate(
        &self,
        device: &core::Device,
        domain: core::MemoryDomain,
        buffer_desc: core::BufferDescriptor,
        label: &str,
    ) -> Result<(core::Buffer, rhi::BufferAllocation), core::BufferError> {
        rhi::BufferAllocator.allocate(device, domain, buffer_desc, label)
    }

    fn free(&self, device: &core::Device, allocation: rhi::BufferAllocation) {
        self.counts.freed_buffers.fetch_add(1, Ordering::Relaxed);
        allocation.destroy(device);
    }
}

struct TrackingReleaseQueue {
    counts: Arc<ReleaseCounts>,
    queue: rhi::ReleaseQueue<ReleaseBatch>,
}

impl traits::ReleaseQueue<ReleaseBatch> for TrackingReleaseQueue {
    fn enqueue(&mut self, release_value: u64, batch: ReleaseBatch) {
        self.counts.queued_batches.fetch_add(1, Ordering::Relaxed);
        self.queue.enqueue(release_value, batch);
    }
    fn pop_completed(&mut self, completed_value: u64) -> Option<ReleaseBatch> {
        self.queue.pop_completed(completed_value)
    }
}

#[test]
#[ignore = "requires a Vulkan 1.4 device with VK_EXT_descriptor_heap"]
fn replace_only_image_allocator() {
    let counts = Arc::new(ReleaseCounts::default());
    let render_device =
        create_test_device(|device| {
            Ok(ResourceManagers::new(device, 1)?
                .with_image_allocator(TrackingResourceAllocator { counts: counts.clone() }))
        });
    let image_desc = ImageDescriptor::new_default_2d(32, 32)
        .format(PixelFormat::RGBA8Unorm)
        .usage(ImageUsageFlags::SAMPLED);
    let image: worse_render::Image<ResourceManagers<rhi::DescriptorAllocator, TrackingResourceAllocator>> =
        render_device
            .create_image(&image_desc, ImageCreateFlags::DEFAULT_SAMPLED_VIEW, "default heap")
            .unwrap();
    let handle = image.default_sampled_handle().unwrap();
    assert_eq!(
        image.default_sampled_index(),
        Some(render_device.descriptor_index(handle).unwrap())
    );
    std::thread::spawn(move || drop(image)).join().unwrap();
    assert_eq!(
        render_device.descriptor_index(handle),
        Err(DescriptorError::InvalidHandle)
    );
    assert_eq!(counts.freed_images.load(Ordering::Relaxed), 0);
    render_device.schedule_releases(0);
    assert_eq!(render_device.collect_completed_releases(), 1);
    assert_eq!(counts.freed_images.load(Ordering::Relaxed), 1);
}

#[test]
#[ignore = "requires a Vulkan 1.4 device with VK_EXT_descriptor_heap"]
fn release_resources_only_after_gpu_completion() {
    let _log = worse_core::log::init(worse_core::log::LogConfig::cli_preset()).unwrap();
    let counts = Arc::new(ReleaseCounts::default());
    let render_device = create_test_device(|device| {
        let descriptor_allocator = rhi::DescriptorAllocator::new(device, 2, "tracked heap")?;
        Ok(
            ResourceManagers::from_descriptor_allocator(TrackingDescriptorAllocator {
                counts: counts.clone(),
                allocator: descriptor_allocator,
            })
            .with_image_allocator(TrackingResourceAllocator { counts: counts.clone() })
            .with_buffer_allocator(TrackingResourceAllocator { counts: counts.clone() })
            .with_release_queue(TrackingReleaseQueue {
                counts: counts.clone(),
                queue: Default::default(),
            }),
        )
    });
    let device = render_device.core_device();
    let timeline = render_device.completion_timeline();
    let submission_gate = core::Timeline::new(device, 0, "hold first submission");
    let buffer = render_device
        .create_buffer(
            core::MemoryDomain::HostVisible,
            core::BufferDescriptor {
                size: 64,
                usage: core::BufferUsageFlags::STORAGE | core::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            },
            "retired buffer",
        )
        .unwrap();
    let image_desc = ImageDescriptor::new_default_2d(32, 32)
        .format(PixelFormat::RGBA8Unorm)
        .usage(ImageUsageFlags::SAMPLED | ImageUsageFlags::STORAGE);
    let flags = ImageCreateFlags::DEFAULT_SAMPLED_VIEW;
    let storage_only = image_desc.usage(ImageUsageFlags::STORAGE);
    assert!(matches!(
        render_device.create_image(&storage_only, flags, "missing usage"),
        Err(DeviceError::Descriptor(DescriptorError::InvalidView(_)))
    ));
    let storage_only_image = render_device
        .create_image(&storage_only, ImageCreateFlags::empty(), "storage only")
        .unwrap();
    assert!(storage_only_image.default_sampled_handle().is_none());
    drop(storage_only_image);
    render_device.schedule_releases(0);
    assert_eq!(render_device.collect_completed_releases(), 0);
    let image = render_device.create_image(&image_desc, flags, "initial").unwrap();
    let sampled_handle = image.default_sampled_handle().unwrap();
    let full_view_desc = image
        .raw()
        .whole_range_descriptor(core::ImageViewKind::D2, core::ImageAspect::Color);
    let storage_view = image
        .create_shader_view(full_view_desc.clone(), ImageDescriptorKind::Storage)
        .unwrap();
    assert_eq!(storage_view.handle().kind(), ImageDescriptorKind::Storage);
    assert_eq!(image.default_sampled_handle(), Some(sampled_handle));
    assert!(matches!(
        render_device.create_image(&image_desc, flags, "full"),
        Err(DeviceError::Descriptor(DescriptorError::Exhausted))
    ));

    let completion_signal = timeline.sync_point(1, core::StageFlags::ALL_COMMANDS);
    assert_eq!(counts.freed_images.load(Ordering::Relaxed), 2); // storage-only image + rollback
    let commands = core::CmdFrame::new(device.main_queue(), "commands")
        .wait_and_reset()
        .begin();
    let encoder = commands.bump_encoder();
    encoder.initialize_image_layout(image.raw(), core::ImageAspect::Color);
    encoder.bind_descriptor_heap(render_device.image_heap_binding());
    let sampled_index = render_device.descriptor_index(sampled_handle).unwrap();
    let storage_index = render_device.descriptor_index(storage_view.handle()).unwrap();
    assert_ne!(storage_index, sampled_index);
    commands.batch(
        [encoder.finish()],
        [submission_gate.sync_point(1, core::StageFlags::ALL_COMMANDS)],
        [completion_signal],
    );
    image.release_shader_view(sampled_handle).unwrap();
    assert_eq!(image.default_sampled_handle(), None);
    assert_eq!(
        render_device.descriptor_index(sampled_handle),
        Err(DescriptorError::InvalidHandle)
    );
    drop(image);
    assert_eq!(
        render_device.descriptor_index(storage_view.handle()),
        Err(DescriptorError::InvalidHandle)
    );
    assert_eq!(render_device.collect_completed_releases(), 0);
    drop(buffer);
    let pending = commands.end_and_submit(completion_signal);
    render_device.schedule_releases(1);
    // Hold the queue until we have polled an actual in-flight submission.
    // Signal before any assertions so a failure cannot strand the queue.
    let completed_before_signal = timeline.completed_value();
    let slots_before_signal = render_device.collect_completed_releases();
    let images_before_signal = counts.freed_images.load(Ordering::Relaxed);
    let buffers_before_signal = counts.freed_buffers.load(Ordering::Relaxed);
    submission_gate.signal(1);
    let commands = pending.wait_and_reset();
    assert_eq!(
        (
            completed_before_signal,
            slots_before_signal,
            images_before_signal,
            buffers_before_signal
        ),
        (0, 0, 2, 0)
    );
    assert_eq!(timeline.completed_value(), 1);
    assert_eq!(render_device.collect_completed_releases(), 2);
    assert_eq!(counts.recycled_slots.load(Ordering::Relaxed), 2);
    assert_eq!(counts.freed_images.load(Ordering::Relaxed), 3);
    assert_eq!(counts.freed_buffers.load(Ordering::Relaxed), 1);
    assert_eq!(counts.queued_batches.load(Ordering::Relaxed), 2);

    let image = render_device.create_image(&image_desc, flags, "reused").unwrap();
    let second_storage_view = image
        .create_shader_view(full_view_desc.clone(), ImageDescriptorKind::Storage)
        .unwrap();
    let mut reused_indices = [
        image.default_sampled_index().unwrap().get(),
        render_device
            .descriptor_index(second_storage_view.handle())
            .unwrap()
            .get(),
    ];
    let mut original_indices = [sampled_index.get(), storage_index.get()];
    reused_indices.sort_unstable();
    original_indices.sort_unstable();
    assert_eq!(reused_indices, original_indices);
    assert_eq!(
        render_device.descriptor_index(sampled_handle),
        Err(DescriptorError::InvalidHandle)
    );
    assert_eq!(
        render_device.descriptor_index(storage_view.handle()),
        Err(DescriptorError::InvalidHandle)
    );
    image.release_shader_view(second_storage_view.handle()).unwrap();
    render_device.schedule_releases(1);
    assert_eq!(render_device.collect_completed_releases(), 1);
    // Four workers compete to allocate, retire and recycle the one remaining slot.
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for _ in 0..64 {
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                    loop {
                        match image.create_shader_view(full_view_desc.clone(), ImageDescriptorKind::Storage) {
                            Ok(view) => {
                                image.release_shader_view(view.handle()).unwrap();
                                render_device.schedule_releases(1);
                                render_device.collect_completed_releases();
                                break;
                            }
                            Err(DescriptorError::Exhausted) => {
                                assert!(std::time::Instant::now() < deadline, "timed out waiting for a slot");
                                std::thread::yield_now();
                            }
                            Err(error) => panic!("{error}"),
                        }
                    }
                }
            });
        }
    });
    drop(commands);
    drop(submission_gate);
    drop(render_device);
    assert_eq!(counts.freed_images.load(Ordering::Relaxed), 3);
    assert_eq!(counts.destroyed_heaps.load(Ordering::Relaxed), 0);
    drop(image); // The final owner also drains the pending batch.
    assert_eq!(counts.freed_images.load(Ordering::Relaxed), 4);
    assert_eq!(counts.destroyed_heaps.load(Ordering::Relaxed), 1);
}
