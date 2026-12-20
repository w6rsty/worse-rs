use std::sync::{Arc, Mutex};

use thiserror::Error;
use worse_rhi::{
    self as rhi, BufferAllocation, ImageAllocation, core,
    descriptor::{DescriptorError, DescriptorHandle, DescriptorIndex, RetiredDescriptor},
    traits::{self, BufferAllocator as _, DescriptorAllocator as _, ImageAllocator as _, ReleaseQueue as _},
};

use crate::{Buffer, Image, ImageCreateFlags};

#[derive(Debug, Error)]
pub enum DeviceError {
    #[error(transparent)]
    Instance(#[from] core::InstanceCreateError),
    #[error(transparent)]
    Device(#[from] core::DeviceCreateError),
    #[error(transparent)]
    Descriptor(#[from] DescriptorError),
    #[error(transparent)]
    Image(#[from] core::ImageError),
    #[error(transparent)]
    Buffer(#[from] core::BufferError),
}

/// Selects the allocators and deferred release queue used by a [`Device`].
/// [`ResourceManagers`] implements this trait for any combination of allocators and queue.
pub trait ResourceManagerSet {
    type DescriptorAllocator: traits::DescriptorAllocator;
    type ImageAllocator: traits::ImageAllocator;
    type BufferAllocator: traits::BufferAllocator;
    type ReleaseQueue: traits::ReleaseQueue<ReleaseBatch>;

    /// Transfers the allocators and release queue to the device.
    fn into_parts(
        self,
    ) -> (
        Self::DescriptorAllocator,
        Self::ImageAllocator,
        Self::BufferAllocator,
        Self::ReleaseQueue,
    );
}

/// Allocators and a deferred release queue for a render device. The device
/// owns them and serializes access to the queue.
///
/// Start with [`ResourceManagers::new`] for the default heap or
/// [`ResourceManagers::from_descriptor_allocator`] for a custom heap. Chain overrides
/// to supply your own image allocator, buffer allocator or release queue.
///
/// ```
/// use worse_render::{Device, DeviceError, ResourceManagers};
/// use worse_rhi::{DescriptorAllocator, traits::ImageAllocator};
///
/// type CustomManagers<CustomImageAllocator> =
///     ResourceManagers<DescriptorAllocator, CustomImageAllocator>;
///
/// fn make_device<CustomImageAllocator: ImageAllocator>(
///     image_allocator: CustomImageAllocator,
/// ) -> Result<Device<CustomManagers<CustomImageAllocator>>, DeviceError> {
///     Device::with_resource_managers(Default::default(), Default::default(), |core| {
///         Ok(ResourceManagers::new(core, 4096)?.with_image_allocator(image_allocator))
///     })
/// }
/// ```
#[must_use = "pass the resource managers to Device::with_resource_managers"]
pub struct ResourceManagers<
    DescriptorAllocator = rhi::DescriptorAllocator,
    ImageAllocator = rhi::ImageAllocator,
    BufferAllocator = rhi::BufferAllocator,
    ReleaseQueue = rhi::ReleaseQueue<ReleaseBatch>,
> {
    descriptor_allocator: DescriptorAllocator,
    image_allocator: ImageAllocator,
    buffer_allocator: BufferAllocator,
    release_queue: ReleaseQueue,
}

impl<DescriptorAllocator, ImageAllocator, BufferAllocator, ReleaseQueue> ResourceManagerSet
    for ResourceManagers<DescriptorAllocator, ImageAllocator, BufferAllocator, ReleaseQueue>
where
    DescriptorAllocator: traits::DescriptorAllocator,
    ImageAllocator: traits::ImageAllocator,
    BufferAllocator: traits::BufferAllocator,
    ReleaseQueue: traits::ReleaseQueue<ReleaseBatch>,
{
    type DescriptorAllocator = DescriptorAllocator;
    type ImageAllocator = ImageAllocator;
    type BufferAllocator = BufferAllocator;
    type ReleaseQueue = ReleaseQueue;

    fn into_parts(self) -> (DescriptorAllocator, ImageAllocator, BufferAllocator, ReleaseQueue) {
        (
            self.descriptor_allocator,
            self.image_allocator,
            self.buffer_allocator,
            self.release_queue,
        )
    }
}

impl ResourceManagers {
    /// Creates the default allocators and release queue. The capacity counts shader views across all images.
    pub fn new(device: &core::Device, image_descriptor_capacity: usize) -> Result<Self, DeviceError> {
        let descriptor_allocator =
            rhi::DescriptorAllocator::new(device, image_descriptor_capacity, "render image heap")?;
        Ok(Self::from_descriptor_allocator(descriptor_allocator))
    }
}

impl<DescriptorAllocator: traits::DescriptorAllocator> ResourceManagers<DescriptorAllocator> {
    /// Uses the supplied descriptor allocator with the default image allocator,
    /// buffer allocator and release queue.
    pub fn from_descriptor_allocator(descriptor_allocator: DescriptorAllocator) -> Self {
        Self {
            descriptor_allocator,
            image_allocator: rhi::ImageAllocator,
            buffer_allocator: rhi::BufferAllocator,
            release_queue: rhi::ReleaseQueue::default(),
        }
    }
}

impl<DescriptorAllocator, ImageAllocator, BufferAllocator, ReleaseQueue>
    ResourceManagers<DescriptorAllocator, ImageAllocator, BufferAllocator, ReleaseQueue>
{
    /// Selects how the device allocates and frees images.
    pub fn with_image_allocator<NewImageAllocator: traits::ImageAllocator>(
        self,
        image_allocator: NewImageAllocator,
    ) -> ResourceManagers<DescriptorAllocator, NewImageAllocator, BufferAllocator, ReleaseQueue> {
        ResourceManagers {
            descriptor_allocator: self.descriptor_allocator,
            image_allocator,
            buffer_allocator: self.buffer_allocator,
            release_queue: self.release_queue,
        }
    }

    /// Selects how the device allocates and frees buffers.
    pub fn with_buffer_allocator<NewBufferAllocator: traits::BufferAllocator>(
        self,
        buffer_allocator: NewBufferAllocator,
    ) -> ResourceManagers<DescriptorAllocator, ImageAllocator, NewBufferAllocator, ReleaseQueue> {
        ResourceManagers {
            descriptor_allocator: self.descriptor_allocator,
            image_allocator: self.image_allocator,
            buffer_allocator,
            release_queue: self.release_queue,
        }
    }

    /// Selects the queue that holds release batches until their GPU work completes.
    pub fn with_release_queue<NewReleaseQueue: traits::ReleaseQueue<ReleaseBatch>>(
        self,
        release_queue: NewReleaseQueue,
    ) -> ResourceManagers<DescriptorAllocator, ImageAllocator, BufferAllocator, NewReleaseQueue> {
        ResourceManagers {
            descriptor_allocator: self.descriptor_allocator,
            image_allocator: self.image_allocator,
            buffer_allocator: self.buffer_allocator,
            release_queue,
        }
    }
}

/// Resources that share a completion value. Custom queues store and return the
/// whole batch so the device can destroy views before their images.
#[derive(Default)]
pub struct ReleaseBatch {
    pub(crate) retired_descriptors: Vec<RetiredDescriptor>,
    pub(crate) target_views: Vec<core::TargetView>,
    pub(crate) image_allocations: Vec<ImageAllocation>,
    pub(crate) buffer_allocations: Vec<BufferAllocation>,
}

impl ReleaseBatch {
    fn is_empty(&self) -> bool {
        self.retired_descriptors.is_empty()
            && self.target_views.is_empty()
            && self.image_allocations.is_empty()
            && self.buffer_allocations.is_empty()
    }
}

struct DeferredReleases<Queue> {
    // Drops from any thread land here until the renderer supplies a completion value.
    pending_batch: ReleaseBatch,
    // Only scheduled batches can be collected, even when the GPU is idle.
    queue: Queue,
    last_scheduled_value: u64,
}

impl<Queue: traits::ReleaseQueue<ReleaseBatch>> DeferredReleases<Queue> {
    fn new(queue: Queue) -> Self {
        Self {
            pending_batch: ReleaseBatch::default(),
            queue,
            last_scheduled_value: 0,
        }
    }

    fn schedule_pending(&mut self, completion_value: u64) {
        assert!(
            completion_value >= self.last_scheduled_value,
            "release timeline moved backwards"
        );
        self.last_scheduled_value = completion_value;
        if !self.pending_batch.is_empty() {
            self.queue
                .enqueue(completion_value, std::mem::take(&mut self.pending_batch));
        }
    }
}

struct DeviceInner<Managers: ResourceManagerSet> {
    // The final owner takes the allocator to destroy its heap before the core device.
    descriptor_allocator: Option<Managers::DescriptorAllocator>,
    image_allocator: Managers::ImageAllocator,
    buffer_allocator: Managers::BufferAllocator,
    // Guards both the pending batch and the queue so scheduling cannot split a drop.
    deferred_releases: Mutex<DeferredReleases<Managers::ReleaseQueue>>,
    // Keep destruction ordered across collectors without holding the queue lock in driver calls.
    collection_lock: Mutex<()>,
    // Rust drops these fields in declaration order after shutdown.
    completion_timeline: core::Timeline,
    core_device: core::Device,
    core_instance: core::Instance,
}

impl<Managers: ResourceManagerSet> DeviceInner<Managers> {
    #[inline]
    fn descriptor_allocator(&self) -> &Managers::DescriptorAllocator {
        self.descriptor_allocator.as_ref().unwrap()
    }

    fn release_completed_batches(&self, completed_value: u64) -> usize {
        let _collection_guard = self.collection_lock.lock().unwrap();
        let mut recycled_slots = 0;
        loop {
            let Some(batch) = self
                .deferred_releases
                .lock()
                .unwrap()
                .queue
                .pop_completed(completed_value)
            else {
                return recycled_slots;
            };
            recycled_slots += batch.retired_descriptors.len();
            for retired in batch.retired_descriptors {
                self.descriptor_allocator().recycle_slot(retired);
            }
            for target_view in batch.target_views {
                self.core_device.destroy_target_view(target_view);
            }
            for allocation in batch.image_allocations {
                self.image_allocator.free(&self.core_device, allocation);
            }
            for allocation in batch.buffer_allocations {
                self.buffer_allocator.free(&self.core_device, allocation);
            }
        }
    }
}

impl<Managers: ResourceManagerSet> Drop for DeviceInner<Managers> {
    fn drop(&mut self) {
        // Once the device is idle we can also release resources dropped after the final submit.
        self.core_device.wait_idle_blocking();
        self.deferred_releases.get_mut().unwrap().schedule_pending(u64::MAX);
        self.release_completed_batches(u64::MAX);
        self.descriptor_allocator.take().unwrap().destroy(&self.core_device);
        self.image_allocator.shutdown(&self.core_device);
        self.buffer_allocator.shutdown(&self.core_device);
    }
}

/// Shared renderer device. Each image and buffer keeps it alive. The last
/// owner waits for the GPU and releases all resources before destroying the device.
pub struct Device<Managers: ResourceManagerSet = ResourceManagers> {
    shared: Arc<DeviceInner<Managers>>,
}

impl<Managers: ResourceManagerSet> Clone for Device<Managers> {
    fn clone(&self) -> Self {
        Self {
            shared: Arc::clone(&self.shared),
        }
    }
}

impl Device {
    /// Uses the default RHI allocators and release queue with space for 65,536 image descriptors.
    pub fn new(
        instance_options: core::InstanceCreateOptions,
        device_options: core::DeviceCreateOptions,
    ) -> Result<Self, DeviceError> {
        Self::with_resource_managers(instance_options, device_options, |device| {
            ResourceManagers::new(device, 65_536)
        })
    }
}

impl<Managers: ResourceManagerSet> Device<Managers> {
    /// Builds resource managers against the newly created core device. The closure's
    /// return type selects the allocators and release queue for this device.
    pub fn with_resource_managers(
        instance_options: core::InstanceCreateOptions,
        device_options: core::DeviceCreateOptions,
        build_resource_managers: impl FnOnce(&core::Device) -> Result<Managers, DeviceError>,
    ) -> Result<Self, DeviceError> {
        let core_instance = core::Instance::new(instance_options)?;
        let core_device = core::Device::new(&core_instance, device_options)?;
        let completion_timeline = core::Timeline::new(&core_device, 0, "render completion");
        let (descriptor_allocator, image_allocator, buffer_allocator, release_queue) =
            build_resource_managers(&core_device)?.into_parts();
        Ok(Self {
            shared: Arc::new(DeviceInner {
                descriptor_allocator: Some(descriptor_allocator),
                image_allocator,
                buffer_allocator,
                deferred_releases: Mutex::new(DeferredReleases::new(release_queue)),
                collection_lock: Mutex::new(()),
                completion_timeline,
                core_device,
                core_instance,
            }),
        })
    }

    pub fn core_instance(&self) -> &core::Instance {
        &self.shared.core_instance
    }

    /// Borrows the core device for operations such as recording commands and creating pipelines.
    pub fn core_device(&self) -> &core::Device {
        &self.shared.core_device
    }

    /// Signal this timeline after the last GPU use of the resources scheduled for release.
    pub fn completion_timeline(&self) -> &core::Timeline {
        &self.shared.completion_timeline
    }

    #[inline]
    pub(crate) fn descriptor_allocator(&self) -> &Managers::DescriptorAllocator {
        self.shared.descriptor_allocator()
    }

    /// Returns the binding for the sampled and storage views allocated by this device.
    pub fn image_heap_binding(&self) -> core::DescriptorHeapBinding {
        self.descriptor_allocator().heap_binding()
    }

    /// Looks up a live handle's shader index. The default allocator checks the
    /// generation with one atomic load and takes no locks.
    #[inline]
    pub fn descriptor_index(&self, handle: DescriptorHandle) -> Result<DescriptorIndex, DescriptorError> {
        self.descriptor_allocator().descriptor_index(handle)
    }

    /// Allocates an image and any default view requested by `flags`.
    pub fn create_image(
        &self,
        image_desc: &core::ImageDescriptor,
        flags: ImageCreateFlags,
        label: impl AsRef<str>,
    ) -> Result<Image<Managers>, DeviceError> {
        self.allocate_image(image_desc, flags, None, label.as_ref())
    }

    /// Places an image in caller-owned memory. Keep the block alive and its
    /// range reserved until [`collect_completed_releases`](Self::collect_completed_releases)
    /// has destroyed this image.
    pub fn create_image_placed(
        &self,
        block: &core::MemoryBlock,
        offset: usize,
        image_desc: &core::ImageDescriptor,
        flags: ImageCreateFlags,
        label: impl AsRef<str>,
    ) -> Result<Image<Managers>, DeviceError> {
        self.allocate_image(
            image_desc,
            flags,
            Some(rhi::ImagePlacement { block, offset }),
            label.as_ref(),
        )
    }

    fn allocate_image(
        &self,
        image_desc: &core::ImageDescriptor,
        flags: ImageCreateFlags,
        placement: Option<rhi::ImagePlacement<'_>>,
        label: &str,
    ) -> Result<Image<Managers>, DeviceError> {
        rhi::validate_image_creation(image_desc, flags)?;
        let allocation = self
            .shared
            .image_allocator
            .allocate(self.core_device(), image_desc, placement, label)?;
        let mut image = rhi::Image::new(allocation);
        if flags.contains(ImageCreateFlags::DEFAULT_SAMPLED_VIEW)
            && let Err(error) = image.create_default_sampled_view(self.descriptor_allocator())
        {
            // Creation failed before the caller could record any use. Free immediately.
            let allocation = image.into_allocation(self.descriptor_allocator(), |retired| {
                self.descriptor_allocator().recycle_slot(retired)
            });
            self.shared.image_allocator.free(self.core_device(), allocation);
            return Err(error.into());
        }
        Ok(Image::new(self.clone(), image))
    }

    /// Allocates a buffer whose destruction is deferred when it is dropped.
    pub fn create_buffer(
        &self,
        domain: core::MemoryDomain,
        buffer_desc: core::BufferDescriptor,
        label: impl AsRef<str>,
    ) -> Result<Buffer<Managers>, DeviceError> {
        let (buffer, allocation) =
            self.shared
                .buffer_allocator
                .allocate(self.core_device(), domain, buffer_desc, label.as_ref())?;
        Ok(Buffer::new(self.clone(), buffer, allocation))
    }

    /// Append one resource and all of its views under the same lock.
    pub(crate) fn defer_release(&self, append: impl FnOnce(&mut ReleaseBatch)) {
        append(&mut self.shared.deferred_releases.lock().unwrap().pending_batch);
    }

    /// Schedules all pending releases for a value on [`completion_timeline`](Self::completion_timeline).
    /// Finish recording on all threads first. The signal must cover every queue
    /// that used these resources. For discarded work, use the last submitted value.
    ///
    /// # Panics
    /// Panics if `completion_value` is lower than the previous scheduled value.
    pub fn schedule_releases(&self, completion_value: u64) {
        self.shared
            .deferred_releases
            .lock()
            .unwrap()
            .schedule_pending(completion_value);
    }

    /// Polls the timeline once and destroys completed batches. Drops since the
    /// last [`schedule_releases`](Self::schedule_releases) stay pending.
    /// Returns the number of descriptor slots made available for reuse.
    pub fn collect_completed_releases(&self) -> usize {
        self.shared
            .release_completed_batches(self.completion_timeline().completed_value())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn retired_descriptor(index: u32) -> RetiredDescriptor {
        RetiredDescriptor::new(DescriptorHandle::new(index, core::ImageDescriptorKind::Sampled).unwrap())
    }

    #[test]
    fn render_resources_are_shareable() {
        fn share<T: Send + Sync>() {}
        share::<Device>();
        share::<Image>();
        share::<ReleaseBatch>();
        assert!(std::mem::needs_drop::<Image>());
        assert!(!std::mem::needs_drop::<rhi::Image>());
    }

    #[test]
    fn pending_releases_wait_for_a_scheduled_completion_value() {
        let mut releases = DeferredReleases::new(rhi::ReleaseQueue::default());
        releases.schedule_pending(3);
        assert!(releases.queue.pop_completed(3).is_none());
        releases.pending_batch.retired_descriptors.push(retired_descriptor(0));
        assert!(releases.queue.pop_completed(u64::MAX).is_none());
        releases.schedule_pending(5);
        releases.pending_batch.retired_descriptors.push(retired_descriptor(1));
        assert!(releases.queue.pop_completed(4).is_none());
        assert_eq!(releases.queue.pop_completed(5).unwrap().retired_descriptors.len(), 1);
        assert!(releases.queue.pop_completed(5).is_none());
        // The next recording was discarded. Its drops still depend on submit 5.
        releases.schedule_pending(5);
        assert!(releases.queue.pop_completed(4).is_none());
        assert_eq!(releases.queue.pop_completed(5).unwrap().retired_descriptors.len(), 1);
        assert!(releases.queue.pop_completed(5).is_none());
    }
}
