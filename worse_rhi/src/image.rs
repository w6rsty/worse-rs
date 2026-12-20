use std::sync::Mutex;

use crate::{
    ImageAllocation,
    core::{self, ImageAspect, ImageDescriptorKind, ImageDimension, ImageUsageFlags, ImageViewKind, PixelFormat},
    descriptor::{DescriptorError, DescriptorHandle, DescriptorIndex, ImageViewList, RetiredDescriptor},
    traits::DescriptorAllocator,
};

bitflags::bitflags! {
    /// Resource management options, independent of the Vulkan image creation flags.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct ImageCreateFlags: u32 {
        /// Create a sampled descriptor covering every mip level and array layer.
        /// Requires [`ImageUsageFlags::SAMPLED`].
        const DEFAULT_SAMPLED_VIEW = 1 << 0;
    }
}

/// A description and a non-owning handle for one shader view. Releasing the
/// view invalidates the handle in every clone.
#[derive(Debug, Clone)]
pub struct ImageView {
    descriptor: core::ImageViewDescriptor,
    handle: DescriptorHandle,
}

impl ImageView {
    pub fn descriptor(&self) -> &core::ImageViewDescriptor {
        &self.descriptor
    }

    /// Pass this handle to the owning allocator to look up the shader index.
    pub fn handle(&self) -> DescriptorHandle {
        self.handle
    }
}

/// An image with explicitly managed shader views. Call [`into_allocation`](Self::into_allocation)
/// to detach its descriptors before returning the image to the image allocator.
#[must_use]
pub struct Image {
    allocation: ImageAllocation,
    // Protects changes to this image's view list. Lookups only read the allocator's slot table.
    views: Mutex<ImageViewList>,
    // A released view may leave a stale handle here. Each lookup checks its generation.
    default_sampled_handle: Option<DescriptorHandle>,
}

impl Image {
    pub fn new(allocation: ImageAllocation) -> Self {
        Self {
            allocation,
            views: Mutex::new(ImageViewList::default()),
            default_sampled_handle: None,
        }
    }

    pub fn raw(&self) -> &core::Image {
        &self.allocation.image
    }

    /// Creates a whole-image sampled view if the previous one is absent or retired.
    pub fn create_default_sampled_view(
        &mut self,
        descriptor_allocator: &impl DescriptorAllocator,
    ) -> Result<(), DescriptorError> {
        if self.default_sampled_handle(descriptor_allocator).is_some() {
            return Ok(());
        }
        let view_desc = default_sampled_view_desc(self.raw())?;
        let view = self.create_shader_view(descriptor_allocator, view_desc, ImageDescriptorKind::Sampled)?;
        self.default_sampled_handle = Some(view.handle());
        Ok(())
    }

    /// Returns the live CPU handle for the default view, if present.
    pub fn default_sampled_handle(&self, descriptor_allocator: &impl DescriptorAllocator) -> Option<DescriptorHandle> {
        self.default_sampled_handle
            .filter(|&handle| descriptor_allocator.descriptor_index(handle).is_ok())
    }

    /// Resolves the default handle in one lookup without locking the view list.
    #[inline]
    pub fn default_sampled_index(&self, descriptor_allocator: &impl DescriptorAllocator) -> Option<DescriptorIndex> {
        descriptor_allocator.descriptor_index(self.default_sampled_handle?).ok()
    }

    /// Allocates one sampled or storage descriptor in the image's heap.
    pub fn create_shader_view(
        &self,
        descriptor_allocator: &impl DescriptorAllocator,
        view_desc: core::ImageViewDescriptor,
        descriptor_kind: ImageDescriptorKind,
    ) -> Result<ImageView, DescriptorError> {
        let handle = descriptor_allocator.allocate_image_descriptor(
            &mut self.views.lock().unwrap(),
            self.raw(),
            &view_desc,
            descriptor_kind,
        )?;
        Ok(ImageView {
            descriptor: view_desc,
            handle,
        })
    }

    /// Detaches one view. Defer recycling the returned slot until its last GPU use.
    pub fn release_shader_view(
        &self,
        descriptor_allocator: &impl DescriptorAllocator,
        handle: DescriptorHandle,
    ) -> Result<RetiredDescriptor, DescriptorError> {
        descriptor_allocator.retire(&mut self.views.lock().unwrap(), handle)
    }

    /// Retires every remaining view and transfers ownership of the allocation.
    /// Both the slots and the allocation must survive their last GPU use.
    pub fn into_allocation(
        mut self,
        descriptor_allocator: &impl DescriptorAllocator,
        on_retire: impl FnMut(RetiredDescriptor),
    ) -> ImageAllocation {
        descriptor_allocator.retire_all(self.views.get_mut().unwrap(), on_retire);
        self.allocation
    }
}

/// Checks the requested default view and cube dimensions before allocating memory.
pub fn validate_image_creation(
    image_desc: &core::ImageDescriptor,
    flags: ImageCreateFlags,
) -> Result<(), DescriptorError> {
    if flags.contains(ImageCreateFlags::DEFAULT_SAMPLED_VIEW) && !image_desc.usage.contains(ImageUsageFlags::SAMPLED) {
        return Err(DescriptorError::InvalidView(
            "default sampled view requires SAMPLED usage",
        ));
    }
    if matches!(image_desc.dimension, ImageDimension::Cube | ImageDimension::CubeArray)
        && (image_desc.array_layers < 6 || image_desc.extent.width != image_desc.extent.height)
    {
        return Err(DescriptorError::InvalidView(
            "cube images require square faces and at least six layers",
        ));
    }
    Ok(())
}

fn default_aspect(format: PixelFormat) -> ImageAspect {
    match format {
        PixelFormat::D16Unorm | PixelFormat::D24UnormS8UInt | PixelFormat::D32Float | PixelFormat::D32FloatS8UInt => {
            ImageAspect::Depth
        }
        PixelFormat::S8UInt => ImageAspect::Stencil,
        _ => ImageAspect::Color,
    }
}

fn default_sampled_view_desc(image: &core::Image) -> Result<core::ImageViewDescriptor, DescriptorError> {
    let kind = match image.dimension {
        ImageDimension::D1 if image.array_layers != 1 => {
            return Err(DescriptorError::InvalidView("1D array views are unsupported"));
        }
        ImageDimension::D1 => ImageViewKind::D1,
        ImageDimension::D2 if image.array_layers > 1 => ImageViewKind::D2Array,
        ImageDimension::D2 => ImageViewKind::D2,
        ImageDimension::D2Array => ImageViewKind::D2Array,
        ImageDimension::D3 => ImageViewKind::D3,
        ImageDimension::Cube => ImageViewKind::Cube,
        ImageDimension::CubeArray => ImageViewKind::CubeArray,
    };
    Ok(image.whole_range_descriptor(kind, default_aspect(image.format)))
}

pub(crate) fn validate_image_view(
    image: &core::Image,
    view_desc: &core::ImageViewDescriptor,
    descriptor_kind: ImageDescriptorKind,
) -> Result<(), DescriptorError> {
    use DescriptorError::InvalidView;

    let required_usage = match descriptor_kind {
        ImageDescriptorKind::Sampled => ImageUsageFlags::SAMPLED,
        ImageDescriptorKind::Storage => ImageUsageFlags::STORAGE,
    };
    if !image.usage.contains(required_usage) {
        return Err(InvalidView("missing image usage for this descriptor kind"));
    }
    if view_desc.format != image.format || view_desc.format == PixelFormat::Undefined {
        return Err(InvalidView("view format must match the image"));
    }
    if view_desc.mip_range.is_empty()
        || view_desc.mip_range.end > image.mip_levels
        || view_desc.layer_range.is_empty()
        || view_desc.layer_range.end > image.array_layers
    {
        return Err(InvalidView("empty or out-of-bounds subresource range"));
    }
    let is_stencil_view = matches!(
        view_desc.format,
        PixelFormat::D24UnormS8UInt | PixelFormat::D32FloatS8UInt
    ) && view_desc.aspect == ImageAspect::Stencil;
    if view_desc.aspect != default_aspect(image.format) && !is_stencil_view {
        return Err(InvalidView("aspect incompatible with format"));
    }
    let layer_count = view_desc.layer_range.end - view_desc.layer_range.start;
    let is_cube_image = matches!(image.dimension, ImageDimension::Cube | ImageDimension::CubeArray);
    let supports_2d_view = is_cube_image || matches!(image.dimension, ImageDimension::D2 | ImageDimension::D2Array);
    let valid_dimensions = match view_desc.kind {
        ImageViewKind::D1 => image.dimension == ImageDimension::D1 && layer_count == 1,
        ImageViewKind::D2 => supports_2d_view && layer_count == 1,
        ImageViewKind::D2Array => supports_2d_view,
        ImageViewKind::D3 => image.dimension == ImageDimension::D3 && layer_count == 1,
        ImageViewKind::Cube => is_cube_image && layer_count == 6,
        ImageViewKind::CubeArray => is_cube_image && layer_count.is_multiple_of(6),
    };
    if !valid_dimensions {
        return Err(InvalidView("view dimension or layer count incompatible with image"));
    }
    Ok(())
}
