use crate::device::{Device, ResourceManagerSet, ResourceManagers};
use worse_rhi::{
    self as rhi, core,
    descriptor::{DescriptorError, DescriptorHandle, DescriptorIndex},
};

/// Owns the image, its shader descriptors and its attachment views. Keep the
/// image alive while recording new commands that use any of its indices.
/// Dropping it invalidates its handles and queues the GPU resources for release.
pub struct Image<Managers: ResourceManagerSet = ResourceManagers> {
    device: Device<Managers>,
    // Taken once on drop so the allocation and all live views go into one batch.
    rhi_image: Option<rhi::Image>,
    // These attachment views must be destroyed before their image.
    target_views: Vec<core::TargetView>,
}

impl<Managers: ResourceManagerSet> Image<Managers> {
    pub(crate) fn new(device: Device<Managers>, rhi_image: rhi::Image) -> Self {
        Self {
            device,
            rhi_image: Some(rhi_image),
            target_views: Vec::new(),
        }
    }

    fn rhi_image(&self) -> &rhi::Image {
        self.rhi_image.as_ref().unwrap()
    }

    /// Borrow for commands only. Destruction is managed by the render device.
    pub fn raw(&self) -> &core::Image {
        self.rhi_image().raw()
    }

    /// Returns the CPU handle for the default sampled view while it is live.
    pub fn default_sampled_handle(&self) -> Option<DescriptorHandle> {
        self.rhi_image()
            .default_sampled_handle(self.device.descriptor_allocator())
    }

    /// Returns the heap index to write into shader data. Returns `None` when
    /// the default view was never created or has been released.
    #[inline]
    pub fn default_sampled_index(&self) -> Option<DescriptorIndex> {
        self.rhi_image()
            .default_sampled_index(self.device.descriptor_allocator())
    }

    /// Adds a sampled or storage view. The image owns the descriptor until
    /// [`release_shader_view`](Self::release_shader_view) or image drop.
    pub fn create_shader_view(
        &self,
        view_desc: core::ImageViewDescriptor,
        descriptor_kind: core::ImageDescriptorKind,
    ) -> Result<rhi::ImageView, DescriptorError> {
        self.rhi_image()
            .create_shader_view(self.device.descriptor_allocator(), view_desc, descriptor_kind)
    }

    /// Invalidates the handle now and queues the slot for deferred reuse.
    pub fn release_shader_view(&self, handle: DescriptorHandle) -> Result<(), DescriptorError> {
        let retired = self
            .rhi_image()
            .release_shader_view(self.device.descriptor_allocator(), handle)?;
        self.device
            .defer_release(|batch| batch.retired_descriptors.push(retired));
        Ok(())
    }

    /// The returned attachment is borrowed from this image. Do not destroy it separately.
    pub fn create_target_view(&mut self, view_desc: &core::ImageViewDescriptor) -> core::TargetView {
        let target_view = self.device.core_device().create_target_view(self.raw(), view_desc);
        self.target_views.push(target_view);
        target_view
    }
}

impl<Managers: ResourceManagerSet> Drop for Image<Managers> {
    fn drop(&mut self) {
        let image = self.rhi_image.take().unwrap();
        self.device.defer_release(|batch| {
            let allocation = image.into_allocation(self.device.descriptor_allocator(), |retired| {
                batch.retired_descriptors.push(retired)
            });
            batch.target_views.append(&mut self.target_views);
            batch.image_allocations.push(allocation);
        });
    }
}
