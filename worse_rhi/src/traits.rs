//! The render device owns these services and handles command submission separately.

use crate::{
    BufferAllocation, ImageAllocation, ImagePlacement, core,
    descriptor::{DescriptorError, DescriptorHandle, DescriptorIndex, ImageViewList, RetiredDescriptor},
};

/// Manages sampled and storage descriptors for a single image heap.
/// Each image has its own [`ImageViewList`]. Custom allocators can use
/// [`ImageViewList::id`] to look up the descriptors they assigned to that image.
pub trait DescriptorAllocator: Send + Sync {
    /// Returns the address ranges needed to bind this heap while recording commands.
    fn heap_binding(&self) -> core::DescriptorHeapBinding;

    /// Writes one descriptor and links it to the image. Publish the handle only
    /// after the heap write succeeds. On error, leave the view list unchanged.
    fn allocate_image_descriptor(
        &self,
        views: &mut ImageViewList,
        image: &core::Image,
        view_desc: &core::ImageViewDescriptor,
        descriptor_kind: core::ImageDescriptorKind,
    ) -> Result<DescriptorHandle, DescriptorError>;

    /// Returns the shader index for a live handle. Reject stale and foreign handles.
    /// The caller must keep the view alive for future recordings that use this index.
    fn descriptor_index(&self, handle: DescriptorHandle) -> Result<DescriptorIndex, DescriptorError>;

    /// Invalidates the CPU handle immediately. Keep the heap slot intact until
    /// [`recycle_slot`](Self::recycle_slot) so submitted commands can still read it.
    fn retire(&self, views: &mut ImageViewList, handle: DescriptorHandle)
    -> Result<RetiredDescriptor, DescriptorError>;

    /// Detaches all remaining views of one image and reports each retired slot once.
    fn retire_all(&self, views: &mut ImageViewList, on_retire: impl FnMut(RetiredDescriptor));

    /// Returns a retired slot to this heap after its last GPU use has completed.
    fn recycle_slot(&self, retired: RetiredDescriptor);

    /// Destroys the heap after all users of its binding have finished.
    fn destroy(self, device: &core::Device);
}

/// Creates images and manages the memory backing them.
pub trait ImageAllocator: Send + Sync {
    /// Choose the memory when `placement` is `None`. An explicit block stays caller-owned.
    fn allocate(
        &self,
        device: &core::Device,
        image_desc: &core::ImageDescriptor,
        placement: Option<ImagePlacement<'_>>,
        label: &str,
    ) -> Result<ImageAllocation, core::ImageError>;

    /// Called after the GPU has finished with the image and its views.
    fn free(&self, device: &core::Device, allocation: ImageAllocation) {
        allocation.destroy(device);
    }

    /// Release any allocator-owned pools after the last allocation has been freed.
    fn shutdown(&mut self, _device: &core::Device) {}
}

/// Creates buffers and keeps mapped pointers out of the release queue.
pub trait BufferAllocator: Send + Sync {
    /// Returns the buffer for CPU access and the allocation for deferred destruction.
    fn allocate(
        &self,
        device: &core::Device,
        domain: core::MemoryDomain,
        buffer_desc: core::BufferDescriptor,
        label: &str,
    ) -> Result<(core::Buffer, BufferAllocation), core::BufferError>;

    /// Called after the GPU has finished with the buffer.
    fn free(&self, device: &core::Device, allocation: BufferAllocation) {
        allocation.destroy(device);
    }

    /// Release any allocator-owned pools after the last allocation has been freed.
    fn shutdown(&mut self, _device: &core::Device) {}
}

/// Holds releases for one timeline. The owning device serializes calls and polls the GPU.
pub trait ReleaseQueue<T>: Send {
    /// Hold `item` until the timeline reaches `release_value`.
    fn enqueue(&mut self, release_value: u64, item: T);

    /// Pop the earliest item whose release value is at most `completed_value`.
    /// Preserve insertion order for equal values.
    fn pop_completed(&mut self, completed_value: u64) -> Option<T>;
}
