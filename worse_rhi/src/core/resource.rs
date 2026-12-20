use ash::vk::{self, TaggedStructure};
use std::{marker::PhantomData, ops::Range, ptr::NonNull, sync::Arc};
use thiserror::Error;
use tracing::debug;

use crate::core::{
    device::{Device, DeviceShared},
    types::*,
    utils::{VulkanCheck, align_up, create_object_debug_label, format_bytes, get_mip_extent_2d},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryDomain {
    DeviceLocal,
    HostVisible,
    Staging,
}

/// vk::MemoryPropertyFlags combination
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MemoryProperties {
    pub(crate) required: vk::MemoryPropertyFlags,
    pub(crate) preferred: vk::MemoryPropertyFlags,
    pub(crate) avoided: vk::MemoryPropertyFlags,
}

impl From<MemoryDomain> for MemoryProperties {
    fn from(value: MemoryDomain) -> Self {
        match value {
            MemoryDomain::DeviceLocal => MemoryProperties {
                required: vk::MemoryPropertyFlags::DEVICE_LOCAL,
                preferred: vk::MemoryPropertyFlags::empty(),
                avoided: vk::MemoryPropertyFlags::HOST_VISIBLE,
            },
            MemoryDomain::HostVisible => MemoryProperties {
                required: vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
                preferred: vk::MemoryPropertyFlags::empty(),
                avoided: vk::MemoryPropertyFlags::empty(),
            },
            MemoryDomain::Staging => MemoryProperties {
                required: vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_CACHED
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
                preferred: vk::MemoryPropertyFlags::empty(),
                avoided: vk::MemoryPropertyFlags::DEVICE_LOCAL,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceMemoryRequirements {
    pub device_size: usize,
    pub device_alignment: usize,
    pub memory_type_bits: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum MemoryBlockError {
    #[error("no capable memory type")]
    NoCapableMemoryType,
    #[error("the mapping call succeeded but returned a null pointer")]
    MapMemoryReturnedNullPointer,
}

#[derive(Debug, Clone, Copy)]
pub struct MemoryBlock {
    pub(crate) memory: vk::DeviceMemory,
    pub size: usize,
    pub memory_type_index: u32,
    pub mapped_ptr: Option<NonNull<u8>>,
}

impl Device {
    pub(crate) fn find_memory_type(
        &self,
        minimum_heap_size: u64,
        memory_type_bits: u32,
        properties: MemoryProperties,
    ) -> Result<u32, MemoryBlockError> {
        let memory_properties = &self.shared.memory_properties;
        // (type index, avoided flags matched, preferred flags matched)
        let mut best: Option<(u32, u32, u32)> = None;

        for index in 0..memory_properties.memory_type_count {
            if memory_type_bits & (1u32 << index) == 0 {
                continue;
            }

            let memory_type = &memory_properties.memory_types[index as usize];
            let flags = memory_type.property_flags;

            if !flags.contains(properties.required) {
                continue;
            }

            let heap = &memory_properties.memory_heaps[memory_type.heap_index as usize];
            if heap.size < minimum_heap_size {
                continue;
            }

            let avoided_count = (flags & properties.avoided).as_raw().count_ones();
            let preferred_count = (flags & properties.preferred).as_raw().count_ones();

            let is_better = match best {
                None => true,
                Some((_, best_avoided, best_preferred)) => {
                    avoided_count < best_avoided || (avoided_count == best_avoided && preferred_count > best_preferred)
                }
            };

            if is_better {
                best = Some((index, avoided_count, preferred_count));
            }
        }

        match best.map(|(index, _, _)| index) {
            Some(index) => Ok(index),
            None => Err(MemoryBlockError::NoCapableMemoryType),
        }
    }

    pub fn create_memory_block(
        &self,
        domain: MemoryDomain,
        size: usize,
        memory_type_bits: u32,
        label: impl AsRef<str>,
    ) -> Result<MemoryBlock, MemoryBlockError> {
        let device = &self.shared;

        let requirements = domain.into();
        let memory_type_index = self.find_memory_type(size as u64, memory_type_bits, requirements)?;

        let mut allocate_flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let allocate_info = vk::MemoryAllocateInfo::default()
            .push(&mut allocate_flags)
            .allocation_size(size as u64)
            .memory_type_index(memory_type_index);
        let memory = unsafe { device.handle.allocate_memory(&allocate_info, None) }.check(device);
        debug!(
            "allocated memory {memory:?}[{}], size {}, domain {domain:?}, memory_type {memory_type_bits:b}",
            label.as_ref(),
            format_bytes(size as u64),
        );
        create_object_debug_label(device, memory, label);

        let mapped_ptr = if requirements.required.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
            let raw = unsafe {
                device
                    .handle
                    .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            }
            .check(device);
            Some(NonNull::new(raw.cast::<u8>()).ok_or(MemoryBlockError::MapMemoryReturnedNullPointer)?)
        } else {
            None
        };

        Ok(MemoryBlock {
            memory,
            size,
            memory_type_index,
            mapped_ptr,
        })
    }

    pub fn destroy_memory_block(&self, block: MemoryBlock) {
        unsafe { self.shared.handle.free_memory(block.memory, None) };
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum BufferError {
    #[error("memory block error: {0}")]
    MemoryBlock(#[from] MemoryBlockError),
    #[error("target buffer has no device address")]
    NoDeviceAddress,
    #[error("placement of buffer is out of bound")]
    PlacementOutOfBound,
    #[error("access of buffer is out of bound")]
    AccessOutOfBound,
    #[error("incapable memory")]
    IncapableMemory,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferDescriptor {
    pub size: usize,
    pub usage: BufferUsageFlags,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Buffer {
    pub(crate) handle: vk::Buffer,
    pub size: usize,
    pub device_address: u64,
    pub ptr: Option<NonNull<u8>>,
}

impl Device {
    fn convert_buffer_desc<'a>(&'a self, desc: &BufferDescriptor) -> vk::BufferCreateInfo<'a> {
        let indices = &self.shared.queue_indices.flat;
        let sharing_mode = if indices.len() > 1 && desc.usage.contains(BufferUsageFlags::SHARED) {
            vk::SharingMode::CONCURRENT
        } else {
            vk::SharingMode::EXCLUSIVE
        };

        vk::BufferCreateInfo::default()
            .size(desc.size as vk::DeviceAddress)
            .usage(desc.usage.into())
            .sharing_mode(sharing_mode)
            .queue_family_indices(&indices)
    }

    pub fn query_buffer_memory_requirements(&self, desc: &BufferDescriptor) -> ResourceMemoryRequirements {
        let buffer_info = self.convert_buffer_desc(&desc);
        let buffer_memory_info = vk::DeviceBufferMemoryRequirements::default().create_info(&buffer_info);
        let mut requirements_info = vk::MemoryRequirements2::default();
        unsafe {
            self.shared
                .handle
                .get_device_buffer_memory_requirements(&buffer_memory_info, &mut requirements_info)
        };
        let requirements = requirements_info.memory_requirements;
        ResourceMemoryRequirements {
            device_size: requirements.size as usize,
            device_alignment: requirements.alignment as usize,
            memory_type_bits: requirements.memory_type_bits,
        }
    }

    fn create_buffer_internal(
        &self,
        desc: BufferDescriptor,
        label: impl AsRef<str>,
    ) -> (vk::Buffer, vk::MemoryRequirements) {
        let device = &self.shared;
        let buffer_info = self.convert_buffer_desc(&desc);
        let buffer = unsafe { device.handle.create_buffer(&buffer_info, None) }.check(device);
        create_object_debug_label(device, buffer, label);
        let requirements = unsafe { device.handle.get_buffer_memory_requirements(buffer) };
        (buffer, requirements)
    }

    pub fn create_buffer_dedicated(
        &self,
        domain: MemoryDomain,
        desc: BufferDescriptor,
        label: impl AsRef<str>,
    ) -> Result<(Buffer, MemoryBlock), BufferError> {
        let (buffer, memory_requirements) = self.create_buffer_internal(desc, &label);
        let allocation_size = memory_requirements.size;
        let block_label = format!("{}_memory", label.as_ref());
        let block = self
            .create_memory_block(
                domain,
                allocation_size as usize,
                memory_requirements.memory_type_bits,
                &block_label,
            )
            .inspect_err(|_| unsafe { self.shared.handle.destroy_buffer(buffer, None) })?;

        let device = &self.shared;
        unsafe { device.handle.bind_buffer_memory(buffer, block.memory, 0) }.check(device);

        let address_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        let device_address = unsafe { device.handle.get_buffer_device_address(&address_info) };

        let buffer = Buffer {
            handle: buffer,
            size: desc.size,
            device_address,
            ptr: block.mapped_ptr.clone(),
        };

        Ok((buffer, block))
    }

    pub fn create_buffer_placed(
        &self,
        block: &MemoryBlock,
        offset: usize,
        desc: BufferDescriptor,
        label: impl AsRef<str>,
    ) -> Result<Buffer, BufferError> {
        let (buffer, memory_requirements) = self.create_buffer_internal(desc, label);

        if memory_requirements.memory_type_bits & (1u32 << block.memory_type_index) == 0 {
            return Err(BufferError::IncapableMemory);
        }

        let placed_size = memory_requirements.size as usize;
        let placed_offset = align_up(offset, memory_requirements.alignment as usize);

        if placed_offset + placed_size > block.size {
            return Err(BufferError::PlacementOutOfBound);
        }

        let device = &self.shared;
        unsafe {
            device
                .handle
                .bind_buffer_memory(buffer, block.memory, placed_offset as vk::DeviceAddress)
        }
        .check(device);

        let address_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        let device_address = unsafe { device.handle.get_buffer_device_address(&address_info) };

        let mapped_ptr = block
            .mapped_ptr
            .and_then(|block_base| Some(unsafe { block_base.byte_add(usize::try_from(placed_offset).unwrap()) }));

        Ok(Buffer {
            handle: buffer,
            size: desc.size,
            device_address,
            ptr: mapped_ptr,
        })
    }

    pub fn destroy_buffer(&self, buffer: Buffer) {
        unsafe { self.shared.handle.destroy_buffer(buffer.handle, None) };
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferSlice<'a, T: bytemuck::Pod> {
    pub ptr: Option<NonNull<u8>>,
    pub device_address: u64,
    pub len: usize,
    _marker: PhantomData<&'a T>,
}

impl<'a, T: bytemuck::Pod> BufferSlice<'a, T> {
    pub fn as_ref(&self) -> &T {
        let ptr = self.ptr.expect("not mapped");
        let type_size = std::mem::size_of::<T>();

        let current_bytes = self.len * type_size;
        assert!(
            current_bytes >= type_size,
            "BufferSlice size ({}) is smaller than type T size ({})",
            current_bytes,
            type_size
        );

        unsafe { &*(ptr.as_ptr().cast::<T>()) }
    }

    pub fn as_mut(&mut self) -> &mut T {
        let ptr = self.ptr.expect("not mapped");
        let type_size = std::mem::size_of::<T>();

        let current_bytes = self.len * type_size;
        assert!(
            current_bytes >= type_size,
            "BufferSlice size ({}) is smaller than type T size ({})",
            current_bytes,
            type_size
        );

        unsafe { &mut *(ptr.as_ptr().cast::<T>()) }
    }

    pub fn as_slice(&self) -> &[T] {
        let ptr = self.ptr.expect("not mapped");
        unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<T>(), self.len) }
    }

    pub fn as_slice_mut(&mut self) -> &mut [T] {
        let ptr = self.ptr.expect("not mapped");
        unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr().cast::<T>(), self.len) }
    }
}

impl Buffer {
    pub fn as_ref<T: bytemuck::Pod>(&self) -> &T {
        let ptr = self.ptr.expect("not mapped");
        let type_size = std::mem::size_of::<T>();
        let type_align = std::mem::align_of::<T>();

        assert!(
            self.size >= type_size,
            "Buffer size ({}) is smaller than type T size ({})",
            self.size,
            type_size
        );

        let base_addr = ptr.as_ptr() as usize;
        assert!(
            base_addr % type_align == 0,
            "Memory address {:#x} is not aligned for type T (required align: {})",
            base_addr,
            type_align
        );

        unsafe { &*(ptr.as_ptr().cast::<T>()) }
    }

    pub fn as_mut<T: bytemuck::Pod>(&mut self) -> &mut T {
        let ptr = self.ptr.expect("not mapped");
        let type_size = std::mem::size_of::<T>();
        let type_align = std::mem::align_of::<T>();

        assert!(
            self.size >= type_size,
            "Buffer size ({}) is smaller than type T size ({})",
            self.size,
            type_size
        );

        let base_addr = ptr.as_ptr() as usize;
        assert!(
            base_addr % type_align == 0,
            "Memory address {:#x} is not aligned for type T (required align: {})",
            base_addr,
            type_align
        );

        unsafe { &mut *(ptr.as_ptr().cast::<T>()) }
    }

    pub fn as_slice<T: bytemuck::Pod>(&self) -> &[T] {
        let ptr = self.ptr.expect("not mapped");
        let count = self.size as usize / std::mem::size_of::<T>();
        unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<T>(), count) }
    }

    pub fn as_slice_mut<T: bytemuck::Pod>(&mut self) -> &mut [T] {
        let ptr = self.ptr.expect("not mapped");
        let count = self.size as usize / std::mem::size_of::<T>();
        unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr().cast::<T>(), count) }
    }

    pub fn slice<T: bytemuck::Pod>(&self, byte_offset: usize, elem_len: usize) -> BufferSlice<'_, T> {
        let elem_size = std::mem::size_of::<T>();
        let elem_alignment = std::mem::align_of::<T>();

        let required_bytes = byte_offset + (elem_size * elem_len);
        assert!(
            required_bytes <= self.size,
            "BufferSlice out of bounds: buffer size {}, required {}",
            self.size,
            required_bytes
        );

        let ptr = self.ptr.and_then(|ptr| {
            let base_addr = ptr.as_ptr() as usize;
            let offset_addr = base_addr + byte_offset;
            assert!(
                offset_addr % elem_alignment == 0,
                "Memory address is not aligned for type T (address: {:#x}, required align: {})",
                offset_addr,
                elem_alignment
            );
            Some(unsafe { ptr.byte_add(byte_offset) })
        });
        let device_address = self.device_address + byte_offset as u64;

        BufferSlice {
            ptr,
            device_address,
            len: elem_len,
            _marker: PhantomData,
        }
    }
}

/// An image and the memory that must be freed with it. Placed images borrow
/// their block from the caller.
pub struct ImageAllocation {
    pub image: Image,
    // Present only when this resource owns the entire block.
    dedicated_memory: Option<vk::DeviceMemory>,
}

impl ImageAllocation {
    pub fn new(image: Image, dedicated_block: Option<MemoryBlock>) -> Self {
        Self {
            image,
            dedicated_memory: dedicated_block.map(|block| block.memory),
        }
    }

    /// Destroy after all views have been released and GPU access has finished.
    pub fn destroy(self, device: &Device) {
        device.destroy_image(self.image);
        if let Some(dedicated_memory) = self.dedicated_memory {
            unsafe { device.shared.handle.free_memory(dedicated_memory, None) };
        }
    }
}

/// Destruction data for a buffer. The mapped CPU pointer stays on [`Buffer`]
/// so the release queue can move this allocation between threads.
pub struct BufferAllocation {
    handle: vk::Buffer,
    // Present only when this resource owns the entire block.
    dedicated_memory: Option<vk::DeviceMemory>,
    /// Identifies the original buffer range for allocators that suballocate memory.
    pub device_address: u64,
}

impl BufferAllocation {
    pub fn new(buffer: &Buffer, dedicated_block: Option<MemoryBlock>) -> Self {
        Self {
            handle: buffer.handle,
            dedicated_memory: dedicated_block.map(|block| block.memory),
            device_address: buffer.device_address,
        }
    }

    /// Destroy after all CPU and GPU accesses to the buffer have finished.
    pub fn destroy(self, device: &Device) {
        unsafe {
            device.shared.handle.destroy_buffer(self.handle, None);
            if let Some(dedicated_memory) = self.dedicated_memory {
                device.shared.handle.free_memory(dedicated_memory, None);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum ImageError {
    #[error("memory block error: {0}")]
    MemoryBlock(#[from] MemoryBlockError),
    #[error("placement of buffer is out of bound")]
    PlacementOutOfBound,
    #[error("access of buffer is out of bound")]
    AccessOutOfBound,
    #[error("incapable memory")]
    IncapableMemory,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageDescriptor {
    pub dimension: ImageDimension,
    pub format: PixelFormat,
    pub extent: Extent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: SampleCount,
    pub usage: ImageUsageFlags,
    pub flags: ImageCreateFlags,
}

impl ImageDescriptor {
    pub fn default() -> Self {
        Self {
            dimension: ImageDimension::D2,
            format: PixelFormat::Undefined,
            extent: Extent3D::default(),
            mip_levels: 1,
            array_layers: 1,
            samples: SampleCount::Count1,
            usage: ImageUsageFlags::empty(),
            flags: ImageCreateFlags::empty(),
        }
    }

    pub fn new_default_2d(width: u32, height: u32) -> Self {
        Self::default().dimension(ImageDimension::D2).extent(Extent3D {
            width,
            height,
            depth: 1,
        })
    }

    pub fn new_default_depth(width: u32, height: u32) -> Self {
        Self::new_default_2d(width, height)
            .format(PixelFormat::D32Float)
            .usage(ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
    }

    pub fn dimension(mut self, dimension: ImageDimension) -> Self {
        self.dimension = dimension;
        self
    }
    pub fn format(mut self, format: PixelFormat) -> Self {
        self.format = format;
        self
    }
    pub fn extent(mut self, extent: Extent3D) -> Self {
        self.extent = extent;
        self
    }
    pub fn mip_levels(mut self, mip_levels: u32) -> Self {
        self.mip_levels = mip_levels;
        self
    }
    pub fn array_layers(mut self, array_layers: u32) -> Self {
        self.array_layers = array_layers;
        self
    }
    pub fn samples(mut self, samples: SampleCount) -> Self {
        self.samples = samples;
        self
    }
    pub fn usage(mut self, usage: ImageUsageFlags) -> Self {
        self.usage = usage;
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Image {
    pub(crate) handle: vk::Image,
    pub dimension: ImageDimension,
    pub format: PixelFormat,
    pub extent: Extent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: SampleCount,
    pub usage: ImageUsageFlags,
}

impl Device {
    fn convert_image_desc<'a>(&'a self, desc: &ImageDescriptor) -> vk::ImageCreateInfo<'a> {
        let indices = &self.shared.queue_indices.flat;
        let sharing_mode = if indices.len() > 1 && desc.flags.contains(ImageCreateFlags::SHARED) {
            vk::SharingMode::CONCURRENT
        } else {
            vk::SharingMode::EXCLUSIVE
        };

        let mut image_flag = vk::ImageCreateFlags::empty();
        if desc.flags.contains(ImageCreateFlags::ALIAS) {
            image_flag |= vk::ImageCreateFlags::ALIAS;
        }
        if desc.flags.contains(ImageCreateFlags::SPARSE) {
            image_flag |= vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY
        }
        if desc.flags.contains(ImageCreateFlags::ALIAS | ImageCreateFlags::SPARSE) {
            image_flag |= vk::ImageCreateFlags::SPARSE_ALIASED;
        }
        if matches!(desc.dimension, ImageDimension::Cube | ImageDimension::CubeArray) {
            image_flag |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }

        vk::ImageCreateInfo::default()
            .image_type(desc.dimension.into())
            .format(desc.format.into())
            .extent(vk::Extent3D {
                width: desc.extent.width,
                height: desc.extent.height,
                depth: desc.extent.depth,
            })
            .mip_levels(desc.mip_levels)
            .array_layers(desc.array_layers)
            .samples(desc.samples.into())
            .usage(desc.usage.into())
            .sharing_mode(sharing_mode)
            .queue_family_indices(&indices)
            .flags(image_flag)
            .tiling(vk::ImageTiling::OPTIMAL)
            .initial_layout(vk::ImageLayout::UNDEFINED)
    }

    pub fn query_image_memory_requirements(&self, desc: &ImageDescriptor) -> ResourceMemoryRequirements {
        let image_info = self.convert_image_desc(desc);
        let image_memory_info = vk::DeviceImageMemoryRequirements::default().create_info(&image_info);
        let mut requirements_info = vk::MemoryRequirements2::default();
        unsafe {
            self.shared
                .handle
                .get_device_image_memory_requirements(&image_memory_info, &mut requirements_info);
        };
        let requirements = requirements_info.memory_requirements;
        ResourceMemoryRequirements {
            device_size: requirements.size as usize,
            device_alignment: requirements.alignment as usize,
            memory_type_bits: requirements.memory_type_bits,
        }
    }

    fn create_image_internal(
        &self,
        desc: &ImageDescriptor,
        label: impl AsRef<str>,
    ) -> (vk::Image, vk::MemoryRequirements) {
        let device = &self.shared;
        let image_info = self.convert_image_desc(&desc);
        let image = unsafe { device.handle.create_image(&image_info, None) }.check(device);
        create_object_debug_label(device, image, label);
        let requirements = unsafe { device.handle.get_image_memory_requirements(image) };
        (image, requirements)
    }

    pub fn create_image_dedicated(
        &self,
        desc: &ImageDescriptor,
        label: impl AsRef<str>,
    ) -> Result<(Image, MemoryBlock), ImageError> {
        let (image, memory_requirements) = self.create_image_internal(desc, &label);
        let allocation_size = memory_requirements.size;
        let block = self
            .create_memory_block(
                MemoryDomain::DeviceLocal,
                allocation_size as usize,
                memory_requirements.memory_type_bits,
                &label,
            )
            .inspect_err(|_| unsafe { self.shared.handle.destroy_image(image, None) })?;

        let device = &self.shared;
        unsafe { device.handle.bind_image_memory(image, block.memory, 0) }.check(device);

        Ok((
            Image {
                handle: image,
                dimension: desc.dimension,
                format: desc.format,
                extent: desc.extent,
                mip_levels: desc.mip_levels,
                array_layers: desc.array_layers,
                samples: desc.samples,
                usage: desc.usage,
            },
            block,
        ))
    }

    pub fn create_image_placed(
        &self,
        block: &MemoryBlock,
        offset: usize,
        desc: &ImageDescriptor,
        label: impl AsRef<str>,
    ) -> Result<Image, ImageError> {
        let (image, memory_requirements) = self.create_image_internal(desc, label);

        if memory_requirements.memory_type_bits & (1u32 << block.memory_type_index) == 0 {
            unsafe { self.shared.handle.destroy_image(image, None) };
            return Err(ImageError::IncapableMemory);
        }

        let placed_size = memory_requirements.size as usize;
        let alignment = memory_requirements.alignment as usize;
        // Check and bind the same aligned offset, including any leading padding.
        let Some(placed_offset) = offset
            .checked_next_multiple_of(alignment)
            .filter(|&start| start <= block.size && placed_size <= block.size - start)
        else {
            unsafe { self.shared.handle.destroy_image(image, None) };
            return Err(ImageError::PlacementOutOfBound);
        };

        let device = &self.shared;
        unsafe {
            device
                .handle
                .bind_image_memory(image, block.memory, placed_offset as vk::DeviceAddress)
        }
        .check(device);

        Ok(Image {
            handle: image,
            dimension: desc.dimension,
            format: desc.format,
            extent: desc.extent,
            mip_levels: desc.mip_levels,
            array_layers: desc.array_layers,
            samples: desc.samples,
            usage: desc.usage,
        })
    }

    pub fn destroy_image(&self, image: Image) {
        unsafe { self.shared.handle.destroy_image(image.handle, None) };
    }
}

#[derive(Debug, Clone)]
pub struct ImageViewDescriptor {
    pub format: PixelFormat,
    pub kind: ImageViewKind,
    pub mip_range: Range<u32>,
    pub layer_range: Range<u32>,
    pub aspect: ImageAspect,
}

impl ImageViewDescriptor {
    pub fn new(
        image: &Image,
        kind: ImageViewKind,
        mip_range: Range<u32>,
        layer_range: Range<u32>,
        aspect: ImageAspect,
    ) -> Self {
        Self {
            format: image.format,
            kind,
            mip_range,
            layer_range,
            aspect,
        }
    }
}

impl Image {
    pub fn whole_range_descriptor(&self, kind: ImageViewKind, aspect: ImageAspect) -> ImageViewDescriptor {
        ImageViewDescriptor::new(
            self,
            kind,
            Range {
                start: 0,
                end: self.mip_levels,
            },
            Range {
                start: 0,
                end: self.array_layers,
            },
            aspect,
        )
    }
}

// image is excluded
impl From<ImageViewDescriptor> for vk::ImageViewCreateInfo<'_> {
    fn from(value: ImageViewDescriptor) -> Self {
        vk::ImageViewCreateInfo::default()
            .image(vk::Image::null())
            .view_type(value.kind.into())
            .format(value.format.into())
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(value.aspect.into())
                    .base_mip_level(value.mip_range.start)
                    .level_count(value.mip_range.end - value.mip_range.start)
                    .base_array_layer(value.layer_range.start)
                    .layer_count(value.layer_range.end - value.layer_range.start),
            )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TargetView {
    pub(crate) handle: vk::ImageView,
    pub format: PixelFormat,
    pub extent: Extent2D,
    pub aspect: ImageAspect,
}

impl Device {
    pub fn create_target_view(&self, image: &Image, view_desc: &ImageViewDescriptor) -> TargetView {
        let device = &self.shared;
        let view_info = vk::ImageViewCreateInfo::from(view_desc.clone()).image(image.handle);
        let view = unsafe { device.handle.create_image_view(&view_info, None) }.check(device);
        let extent = get_mip_extent_2d(
            Extent2D {
                width: image.extent.width,
                height: image.extent.height,
            },
            view_desc.mip_range.start,
        );
        TargetView {
            handle: view,
            format: image.format,
            extent,
            aspect: view_desc.aspect,
        }
    }

    pub fn destroy_target_view(&self, view: TargetView) {
        unsafe { self.shared.handle.destroy_image_view(view.handle, None) };
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SamplerDescriptor {
    pub min_filter: FilterKind,
    pub mag_filter: FilterKind,
    pub mipmap_mode: FilterKind,
    pub address_u: AddressMode,
    pub address_v: AddressMode,
    pub address_w: AddressMode,
    pub anisotropic: Option<f32>,
    pub compare: Option<CompareOp>,
}

impl Default for SamplerDescriptor {
    fn default() -> Self {
        Self {
            min_filter: FilterKind::Linear,
            mag_filter: FilterKind::Linear,
            mipmap_mode: FilterKind::Linear,
            address_u: AddressMode::Repeat,
            address_v: AddressMode::Repeat,
            address_w: AddressMode::Repeat,
            anisotropic: None,
            compare: None,
        }
    }
}

impl From<SamplerDescriptor> for vk::SamplerCreateInfo<'static> {
    fn from(value: SamplerDescriptor) -> Self {
        let mut info = vk::SamplerCreateInfo::default()
            .min_filter(value.min_filter.into())
            .mag_filter(value.mag_filter.into())
            .mipmap_mode(value.mipmap_mode.into())
            .address_mode_u(value.address_u.into())
            .address_mode_v(value.address_v.into())
            .address_mode_w(value.address_w.into());
        info = if let Some(anisotropic) = value.anisotropic {
            info.anisotropy_enable(true).max_anisotropy(anisotropic)
        } else {
            info.anisotropy_enable(false)
        };
        info = if let Some(compare) = value.compare {
            info.compare_enable(true).compare_op(compare.into())
        } else {
            info.compare_enable(false)
        };

        info
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum DescriptorHeapError {
    #[error("buffer creation error: {0}")]
    BufferCreationFailed(#[from] BufferError),
    #[error("capacity overflow")]
    CapacityOverflow,
    #[error("failed to write image descriptor: {0:?}")]
    ImageWriteFailed(vk::Result),
    #[error("descriptor index out of bound. heap capacity {0}, given {1}")]
    IndexOutOfBound(usize, usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DescriptorHeapKind {
    Image,
    Sampler,
}

/// A fixed number of descriptors in a mapped buffer. All ranges below are
/// byte offsets from the start of that buffer.
pub struct DescriptorHeap {
    device: Arc<DeviceShared>,
    /// Number of usable slots, excluding padding and the driver-reserved range.
    pub capacity: usize,
    pub kind: DescriptorHeapKind,
    pub(crate) buffer: Buffer,
    pub(crate) memory: MemoryBlock,
    // Slot zero starts here, after any padding needed to align the GPU address.
    pub(crate) descriptor_range: Range<usize>,
    // The driver owns these bytes. They are part of the binding but cannot hold views.
    pub(crate) reserved_range: Range<usize>,
    pub(crate) descriptor_size: usize,
}

impl Device {
    /// Allocates a mapped heap with space for `capacity` descriptors and the
    /// reserved range required by the driver.
    pub fn create_descriptor_heap(
        &self,
        capacity: usize,
        kind: DescriptorHeapKind,
        label: impl AsRef<str>,
    ) -> Result<DescriptorHeap, DescriptorHeapError> {
        let props = &self.shared.properties.descriptor_heap;

        let (reserved_alignment, heap_alignment, reserved_size, descriptor_size, max_heap_size) = match kind {
            DescriptorHeapKind::Image => (
                props.image_descriptor_alignment.max(props.buffer_descriptor_alignment),
                props.resource_heap_alignment,
                props.min_resource_heap_reserved_range,
                props.image_descriptor_size,
                props.max_resource_heap_size,
            ),
            DescriptorHeapKind::Sampler => (
                props.sampler_descriptor_alignment,
                props.sampler_heap_alignment,
                props.min_sampler_heap_reserved_range,
                props.sampler_descriptor_size,
                props.max_sampler_heap_size,
            ),
        };

        let descriptor_bytes = (capacity as u64)
            .checked_mul(descriptor_size)
            .ok_or(DescriptorHeapError::CapacityOverflow)?;

        let reserved_offset = descriptor_bytes
            .checked_next_multiple_of(reserved_alignment)
            .ok_or(DescriptorHeapError::CapacityOverflow)?;
        let heap_size = reserved_offset
            .checked_add(reserved_size)
            .filter(|&size| size <= max_heap_size)
            .ok_or(DescriptorHeapError::CapacityOverflow)?;

        let allocation_alignment = heap_alignment.max(reserved_alignment).max(16);
        let alignment_padding = allocation_alignment - 1;
        let allocation_size = heap_size
            .checked_add(alignment_padding)
            .and_then(|size| usize::try_from(size).ok())
            .ok_or(DescriptorHeapError::CapacityOverflow)?;

        let backing_buffer_label = format!("{}_back_buffer", label.as_ref());
        let (buffer, memory) = self.create_buffer_dedicated(
            MemoryDomain::HostVisible,
            BufferDescriptor {
                size: allocation_size,
                usage: BufferUsageFlags::SHADER_DEVICE_ADDRESS | BufferUsageFlags::DESCRIPTOR_HEAP,
            },
            &backing_buffer_label,
        )?;

        let heap_address = align_up(buffer.device_address, allocation_alignment);
        let heap_offset = heap_address - buffer.device_address;

        // Buffer layout from low to high addresses
        // | alignment padding | descriptors | gap | driver-reserved bytes | unused tail |
        //                     ^ heap_offset       ^ reserved_start
        // The binding starts at heap_offset. Vulkan measures reserved_offset from there.
        let descriptor_start = heap_offset as usize;
        let descriptor_end = descriptor_start + descriptor_bytes as usize;
        let reserved_start = (heap_offset + reserved_offset) as usize;
        let reserved_end = reserved_start + reserved_size as usize;

        debug_assert!(reserved_end <= allocation_size);

        Ok(DescriptorHeap {
            device: self.shared.clone(),
            capacity,
            kind,
            buffer,
            memory,
            descriptor_range: descriptor_start..descriptor_end,
            reserved_range: reserved_start..reserved_end,
            descriptor_size: descriptor_size as usize,
        })
    }

    pub fn destroy_descriptor_heap(&self, heap: DescriptorHeap) {
        self.destroy_buffer(heap.buffer);
        self.destroy_memory_block(heap.memory);
    }
}

/// Copyable binding for command recording. It carries no mapped pointer and
/// does not keep the heap alive. Keep the heap until the last GPU use completes.
#[derive(Clone, Copy)]
pub struct DescriptorHeapBinding {
    pub(crate) kind: DescriptorHeapKind,
    // GPU address of slot zero. The binding excludes the buffer's leading padding.
    pub(crate) device_address: u64,
    pub(crate) heap_size: u64,
    // Byte offset from device_address, relative to the bound range.
    pub(crate) reserved_offset: u64,
    pub(crate) reserved_size: u64,
}

impl From<&DescriptorHeap> for DescriptorHeapBinding {
    fn from(heap: &DescriptorHeap) -> Self {
        Self {
            kind: heap.kind,
            device_address: heap.buffer.device_address + heap.descriptor_range.start as u64,
            heap_size: (heap.reserved_range.end - heap.descriptor_range.start) as u64,
            reserved_offset: (heap.reserved_range.start - heap.descriptor_range.start) as u64,
            reserved_size: (heap.reserved_range.end - heap.reserved_range.start) as u64,
        }
    }
}

impl DescriptorHeap {
    fn write_image_descriptor(
        &self,
        index: usize,
        image: &Image,
        view_desc: &ImageViewDescriptor,
        kind: ImageDescriptorKind,
    ) -> Result<(), DescriptorHeapError> {
        assert_eq!(self.kind, DescriptorHeapKind::Image);
        if index >= self.capacity {
            return Err(DescriptorHeapError::IndexOutOfBound(self.capacity, index));
        }

        let mut view_usage = vk::ImageViewUsageCreateInfo::default().usage(kind.into());
        let mut view_info = vk::ImageViewCreateInfo::from(view_desc.clone()).image(image.handle);
        view_info = view_info.push(&mut view_usage);
        let image_info = [vk::ImageDescriptorInfoEXT::default()
            .view(&view_info)
            .layout(vk::ImageLayout::GENERAL)];

        let mut resource_data = vk::ResourceDescriptorDataEXT::default();
        resource_data.p_image = image_info.as_ptr();
        let resource_descriptors = [vk::ResourceDescriptorInfoEXT::default()
            .ty(kind.into())
            .data(resource_data)];

        // The bounds check above keeps this write inside a single mapped slot.
        let slot_bytes = unsafe {
            let offset = self.descriptor_range.start + index * self.descriptor_size;
            let ptr = self.buffer.ptr.unwrap().add(offset).as_ptr();
            core::slice::from_raw_parts_mut(ptr, self.descriptor_size)
        };
        let destinations = [vk::HostAddressRangeEXT::default().address(slot_bytes)];

        let device = &self.device;
        let extension = &device.extensions.descriptor_heap;
        unsafe { extension.write_resource_descriptors(&resource_descriptors, &destinations) }
            .map_err(DescriptorHeapError::ImageWriteFailed)
    }

    pub fn write_sampled_image(
        &self,
        index: usize,
        image: &Image,
        view_desc: &ImageViewDescriptor,
    ) -> Result<(), DescriptorHeapError> {
        self.write_image_descriptor(index, image, view_desc, ImageDescriptorKind::Sampled)
    }

    pub fn write_storage_image(
        &self,
        index: usize,
        image: &Image,
        view_desc: &ImageViewDescriptor,
    ) -> Result<(), DescriptorHeapError> {
        self.write_image_descriptor(index, image, view_desc, ImageDescriptorKind::Storage)
    }

    pub fn write_sampler(&self, index: usize, desc: &SamplerDescriptor) -> Result<(), DescriptorHeapError> {
        assert_eq!(self.kind, DescriptorHeapKind::Sampler);
        if index >= self.capacity {
            return Err(DescriptorHeapError::IndexOutOfBound(self.capacity, index));
        }

        let samplers = [(*desc).into()];

        let descriptor_range = unsafe {
            let offset = self.descriptor_range.start + index * self.descriptor_size;
            let ptr = self.buffer.ptr.unwrap().add(offset).as_ptr();
            core::slice::from_raw_parts_mut(ptr, self.descriptor_size)
        };
        let descriptors = [vk::HostAddressRangeEXT::default().address(descriptor_range)];

        let device = &self.device;
        let extension = &device.extensions.descriptor_heap;
        unsafe { extension.write_sampler_descriptors(&samplers, &descriptors) }.check(device);
        Ok(())
    }
}
