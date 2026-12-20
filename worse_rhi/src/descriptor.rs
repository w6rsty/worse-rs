//! Each image descriptor has one fixed heap slot. Retiring a handle blocks new
//! CPU lookups immediately. Only recycle the slot after the last GPU read.

use std::{
    num::NonZeroU64,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use crate::{
    core::{self, ImageDescriptorKind},
    traits,
};
use thiserror::Error;

const SLOT_BITS: u32 = 24;
const MAX_DESCRIPTOR_COUNT: usize = 1 << SLOT_BITS;
const NO_SLOT: u32 = u32::MAX;

// A process-wide generation also rejects a handle from a different heap. Never
// wrap an old generation back into circulation, even after an allocator is dropped.
static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

/// CPU handle for a single allocation. Copying a handle does not extend its lifetime.
/// The low 24 bits identify the slot, followed by one kind bit and 39 generation bits.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct DescriptorHandle(NonZeroU64);

impl DescriptorHandle {
    /// Creates a unique handle for an allocator that has already reserved `index`.
    pub fn new(index: u32, kind: ImageDescriptorKind) -> Result<Self, DescriptorError> {
        if index as usize >= MAX_DESCRIPTOR_COUNT {
            return Err(DescriptorError::InvalidCapacity);
        }
        let generation = NEXT_GENERATION
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                (value < (1 << (63 - SLOT_BITS))).then_some(value + 1)
            })
            .map_err(|_| DescriptorError::GenerationExhausted)?;
        let storage_bit = u64::from(kind == ImageDescriptorKind::Storage);
        let bits = (generation << (SLOT_BITS + 1)) | (storage_bit << SLOT_BITS) | u64::from(index);
        Ok(Self(NonZeroU64::new(bits).unwrap()))
    }

    #[inline]
    fn slot(self) -> u32 {
        self.0.get() as u32 & (MAX_DESCRIPTOR_COUNT as u32 - 1)
    }

    pub fn kind(self) -> ImageDescriptorKind {
        if self.0.get() & (1 << SLOT_BITS) == 0 {
            ImageDescriptorKind::Sampled
        } else {
            ImageDescriptorKind::Storage
        }
    }
}

impl std::fmt::Debug for DescriptorHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("DescriptorHandle").field(&self.kind()).finish()
    }
}

/// Shader-visible slot in the currently bound heap. Can be stored directly in
/// uniform buffers. Reusing a slot changes its contents without changing this index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(transparent)]
pub struct DescriptorIndex(u32);

impl DescriptorIndex {
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    #[inline]
    pub fn get(self) -> u32 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum DescriptorError {
    #[error(transparent)]
    Heap(#[from] core::DescriptorHeapError),
    #[error("descriptor capacity must be in 1..={MAX_DESCRIPTOR_COUNT}")]
    InvalidCapacity,
    #[error("no free image descriptors")]
    Exhausted,
    #[error("descriptor generation exhausted")]
    GenerationExhausted,
    #[error("descriptor is stale or belongs to another heap or image")]
    InvalidHandle,
    #[error("invalid image view: {0}")]
    InvalidView(&'static str),
}

struct MappedHeap {
    heap: core::DescriptorHeap,
}
// SAFETY: Only this allocator owns the mapped buffer. Moving its pointer between
// threads preserves the Vulkan mapping. The mutex serializes descriptor writes,
// and no reference to the heap or its mapping escapes.
unsafe impl Send for MappedHeap {}

/// Identifies the allocation that occupied a retired slot. Return it to the same
/// allocator once all commands using the descriptor have completed.
#[must_use]
#[derive(Debug)]
pub struct RetiredDescriptor {
    handle: DescriptorHandle,
}

impl RetiredDescriptor {
    pub fn new(handle: DescriptorHandle) -> Self {
        Self { handle }
    }
    pub fn handle(&self) -> DescriptorHandle {
        self.handle
    }
}

/// Fixed-capacity heap shared by sampled and storage views.
/// The owner must call [`destroy`](Self::destroy) after the GPU finishes using the heap.
pub struct DescriptorAllocator {
    // Serialize writes through the heap's mapped pointer.
    mapped_heap: Mutex<MappedHeap>,
    // Recording commands can copy this binding without taking the write lock.
    heap_binding: core::DescriptorHeapBinding,
    supports_cube_arrays: bool,
    table: DescriptorTable,
}

impl DescriptorAllocator {
    /// Reserves all heap slots and their bookkeeping up front.
    pub fn new(device: &core::Device, capacity: usize, label: impl AsRef<str>) -> Result<Self, DescriptorError> {
        if !(1..=MAX_DESCRIPTOR_COUNT).contains(&capacity) {
            return Err(DescriptorError::InvalidCapacity);
        }
        let heap = device.create_descriptor_heap(capacity, core::DescriptorHeapKind::Image, label)?;
        Ok(Self {
            heap_binding: (&heap).into(),
            mapped_heap: Mutex::new(MappedHeap { heap }),
            supports_cube_arrays: device.shared.features.core.image_cube_array != 0,
            table: DescriptorTable::new(capacity),
        })
    }

    /// Total slots, including live descriptors and slots awaiting GPU completion.
    pub fn capacity(&self) -> usize {
        self.table.live_handles.len()
    }

    /// Releases the heap and its memory on the device that created it.
    pub fn destroy(self, device: &core::Device) {
        device.destroy_descriptor_heap(self.mapped_heap.into_inner().unwrap().heap);
    }
}

impl traits::DescriptorAllocator for DescriptorAllocator {
    fn heap_binding(&self) -> core::DescriptorHeapBinding {
        self.heap_binding
    }

    fn allocate_image_descriptor(
        &self,
        views: &mut ImageViewList,
        image: &core::Image,
        view_desc: &core::ImageViewDescriptor,
        descriptor_kind: ImageDescriptorKind,
    ) -> Result<DescriptorHandle, DescriptorError> {
        crate::image::validate_image_view(image, view_desc, descriptor_kind)?;
        if view_desc.kind == core::ImageViewKind::CubeArray && !self.supports_cube_arrays {
            return Err(DescriptorError::InvalidView(
                "cube array views are unsupported on this device",
            ));
        }
        self.table.allocate(views, descriptor_kind, |slot| {
            let mapped = self.mapped_heap.lock().unwrap();
            match descriptor_kind {
                ImageDescriptorKind::Sampled => mapped.heap.write_sampled_image(slot, image, view_desc),
                ImageDescriptorKind::Storage => mapped.heap.write_storage_image(slot, image, view_desc),
            }
        })
    }

    #[inline]
    fn descriptor_index(&self, handle: DescriptorHandle) -> Result<DescriptorIndex, DescriptorError> {
        self.table.descriptor_index(handle)
    }

    fn retire(
        &self,
        views: &mut ImageViewList,
        handle: DescriptorHandle,
    ) -> Result<RetiredDescriptor, DescriptorError> {
        self.table.retire(views, handle)
    }

    fn retire_all(&self, views: &mut ImageViewList, on_retire: impl FnMut(RetiredDescriptor)) {
        self.table.retire_all(views, on_retire);
    }

    fn recycle_slot(&self, retired: RetiredDescriptor) {
        self.table.recycle_slot(retired);
    }

    fn destroy(self, device: &core::Device) {
        DescriptorAllocator::destroy(self, device);
    }
}

/// Per-image head of the linked list of live shader views.
/// The allocator keeps the links in its slot table.
pub struct ImageViewList {
    list_id: u64,
    first_slot: u32,
    // The first successful allocation binds the list to a heap for its lifetime.
    heap_id: Option<u64>,
}

static NEXT_LIST_OR_HEAP_ID: AtomicU64 = AtomicU64::new(1);

impl Default for ImageViewList {
    fn default() -> Self {
        Self {
            list_id: NEXT_LIST_OR_HEAP_ID.fetch_add(1, Ordering::Relaxed),
            first_slot: NO_SLOT,
            heap_id: None,
        }
    }
}

impl ImageViewList {
    pub fn id(&self) -> u64 {
        self.list_id
    }
}

struct DescriptorTable {
    heap_id: u64,
    // Indexed by physical heap slot. Zero blocks lookups while the slot is free,
    // being written or waiting for GPU completion.
    live_handles: Box<[AtomicU64]>,
    // Only allocation, retirement and recycling need the list lock.
    slots: Mutex<SlotLists>,
}

struct SlotEntry {
    // The live view's list ID, the retired handle bits awaiting recycling, or zero when free.
    list_id_or_retired_handle: u64,
    prev_slot: u32,
    // Links to the next view while live, or the next available slot while free.
    next_slot: u32,
}

struct SlotLists {
    // Each entry has the same index as its descriptor in the GPU heap.
    entries: Box<[SlotEntry]>,
    first_free_slot: u32,
}

impl SlotLists {
    fn push_free_slot(&mut self, slot: u32) {
        self.entries[slot as usize] = SlotEntry {
            list_id_or_retired_handle: 0,
            prev_slot: NO_SLOT,
            next_slot: self.first_free_slot,
        };
        self.first_free_slot = slot;
    }
}

impl DescriptorTable {
    fn new(capacity: usize) -> Self {
        let entries = (0..capacity as u32)
            .map(|slot| SlotEntry {
                list_id_or_retired_handle: 0,
                prev_slot: NO_SLOT,
                next_slot: if slot + 1 == capacity as u32 { NO_SLOT } else { slot + 1 },
            })
            .collect();
        Self {
            heap_id: NEXT_LIST_OR_HEAP_ID.fetch_add(1, Ordering::Relaxed),
            live_handles: (0..capacity).map(|_| AtomicU64::new(0)).collect(),
            slots: Mutex::new(SlotLists {
                entries,
                first_free_slot: 0,
            }),
        }
    }

    #[inline]
    fn descriptor_index(&self, handle: DescriptorHandle) -> Result<DescriptorIndex, DescriptorError> {
        let slot = handle.slot();
        // Pair with the release store in allocate. Comparing the full handle detects
        // slot reuse as well as handles issued by another heap.
        let live_handle = self
            .live_handles
            .get(slot as usize)
            .ok_or(DescriptorError::InvalidHandle)?;
        if live_handle.load(Ordering::Acquire) != handle.0.get() {
            return Err(DescriptorError::InvalidHandle);
        }
        Ok(DescriptorIndex(slot))
    }

    fn allocate(
        &self,
        views: &mut ImageViewList,
        descriptor_kind: ImageDescriptorKind,
        write_descriptor: impl FnOnce(usize) -> Result<(), core::DescriptorHeapError>,
    ) -> Result<DescriptorHandle, DescriptorError> {
        if views.heap_id.is_some_and(|heap_id| heap_id != self.heap_id) {
            return Err(DescriptorError::InvalidHandle);
        }
        let (slot, handle) = {
            let mut slots = self.slots.lock().unwrap();
            let slot = slots.first_free_slot;
            if slot == NO_SLOT {
                return Err(DescriptorError::Exhausted);
            }
            let handle = DescriptorHandle::new(slot, descriptor_kind)?;
            slots.first_free_slot = slots.entries[slot as usize].next_slot;
            (slot, handle)
        };

        // The reserved slot is off both lists. Other threads can update their
        // lists while the driver writes this descriptor.
        let result = write_descriptor(slot as usize);
        let mut slots = self.slots.lock().unwrap();
        if let Err(error) = result {
            slots.push_free_slot(slot);
            return Err(error.into());
        }
        if views.first_slot != NO_SLOT {
            slots.entries[views.first_slot as usize].prev_slot = slot;
        }
        slots.entries[slot as usize] = SlotEntry {
            list_id_or_retired_handle: views.list_id,
            prev_slot: NO_SLOT,
            next_slot: views.first_slot,
        };
        views.first_slot = slot;
        views.heap_id = Some(self.heap_id);
        // Publish only after both the heap write and the view links are complete.
        self.live_handles[slot as usize].store(handle.0.get(), Ordering::Release);
        Ok(handle)
    }

    fn retire(
        &self,
        views: &mut ImageViewList,
        handle: DescriptorHandle,
    ) -> Result<RetiredDescriptor, DescriptorError> {
        let mut slots = self.slots.lock().unwrap();
        let slot = self.descriptor_index(handle)?.get();
        if slots.entries[slot as usize].list_id_or_retired_handle != views.list_id {
            return Err(DescriptorError::InvalidHandle);
        }
        Ok(self.unlink_view(&mut slots, views, slot))
    }

    fn retire_all(&self, views: &mut ImageViewList, mut on_retire: impl FnMut(RetiredDescriptor)) {
        if views.first_slot == NO_SLOT {
            return;
        }
        assert_eq!(
            views.heap_id,
            Some(self.heap_id),
            "view list belongs to another allocator"
        );
        while views.first_slot != NO_SLOT {
            // Never invoke a user callback with the allocation lock held.
            let slot = views.first_slot;
            let retired = self.unlink_view(&mut self.slots.lock().unwrap(), views, slot);
            on_retire(retired);
        }
    }

    fn unlink_view(&self, slots: &mut SlotLists, views: &mut ImageViewList, slot: u32) -> RetiredDescriptor {
        // Invalidate CPU lookups now. The heap bytes stay intact until slot reuse.
        let handle_bits = self.live_handles[slot as usize].swap(0, Ordering::AcqRel);
        let SlotEntry {
            prev_slot, next_slot, ..
        } = slots.entries[slot as usize];
        if prev_slot == NO_SLOT {
            views.first_slot = next_slot;
        } else {
            slots.entries[prev_slot as usize].next_slot = next_slot;
        }
        if next_slot != NO_SLOT {
            slots.entries[next_slot as usize].prev_slot = prev_slot;
        }
        slots.entries[slot as usize].list_id_or_retired_handle = handle_bits;
        RetiredDescriptor::new(DescriptorHandle(NonZeroU64::new(handle_bits).unwrap()))
    }

    fn recycle_slot(&self, retired: RetiredDescriptor) {
        let slot = retired.handle.slot();
        let mut slots = self.slots.lock().unwrap();
        assert_eq!(
            self.live_handles[slot as usize].load(Ordering::Relaxed),
            0,
            "slot is live_handle"
        );
        assert_eq!(
            slots.entries[slot as usize].list_id_or_retired_handle,
            retired.handle.0.get(),
            "wrong retirement token"
        );
        slots.push_free_slot(slot);
    }
}
