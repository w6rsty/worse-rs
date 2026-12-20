use crate::{BufferAllocation, ImageAllocation, core, traits};

/// Location in a caller-owned memory block. Keep the range reserved until
/// the image has been destroyed, including any time spent awaiting GPU completion.
#[derive(Clone, Copy)]
pub struct ImagePlacement<'a> {
    pub block: &'a core::MemoryBlock,
    /// Byte offset in the block. The default allocator rounds up to the required alignment.
    pub offset: usize,
}

/// Allocates dedicated image memory unless the caller supplies a placement.
#[derive(Default)]
pub struct ImageAllocator;

impl traits::ImageAllocator for ImageAllocator {
    fn allocate(
        &self,
        device: &core::Device,
        image_desc: &core::ImageDescriptor,
        placement: Option<ImagePlacement<'_>>,
        label: &str,
    ) -> Result<ImageAllocation, core::ImageError> {
        if let Some(placement) = placement {
            let image = device.create_image_placed(placement.block, placement.offset, image_desc, label)?;
            Ok(ImageAllocation::new(image, None))
        } else {
            let (image, memory) = device.create_image_dedicated(image_desc, label)?;
            Ok(ImageAllocation::new(image, Some(memory)))
        }
    }
}

/// Allocates a dedicated memory block for each buffer.
#[derive(Default)]
pub struct BufferAllocator;

impl traits::BufferAllocator for BufferAllocator {
    fn allocate(
        &self,
        device: &core::Device,
        domain: core::MemoryDomain,
        buffer_desc: core::BufferDescriptor,
        label: &str,
    ) -> Result<(core::Buffer, BufferAllocation), core::BufferError> {
        let (buffer, memory) = device.create_buffer_dedicated(domain, buffer_desc, label)?;
        Ok((buffer, BufferAllocation::new(&buffer, Some(memory))))
    }
}
