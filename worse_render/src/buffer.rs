use crate::device::{Device, ResourceManagerSet, ResourceManagers};
use worse_rhi::{BufferAllocation, core};

/// A buffer whose GPU resources are released after the last submission using it.
pub struct Buffer<Managers: ResourceManagerSet = ResourceManagers> {
    device: Device<Managers>,
    // The mapped pointer stays here and never enters the shared release queue.
    raw: core::Buffer,
    // Taken once on drop and moved to the pending batch.
    allocation: Option<BufferAllocation>,
}

impl<Managers: ResourceManagerSet> Buffer<Managers> {
    pub(crate) fn new(device: Device<Managers>, raw: core::Buffer, allocation: BufferAllocation) -> Self {
        Self {
            device,
            raw,
            allocation: Some(allocation),
        }
    }

    /// Borrows the buffer for command recording. The render device handles destruction.
    pub fn raw(&self) -> &core::Buffer {
        &self.raw
    }

    /// Borrows the mapped memory. Wait for conflicting GPU accesses before writing.
    pub fn as_slice_mut<T: bytemuck::Pod>(&mut self) -> &mut [T] {
        self.raw.as_slice_mut()
    }
}

impl<Managers: ResourceManagerSet> Drop for Buffer<Managers> {
    fn drop(&mut self) {
        self.device
            .defer_release(|batch| batch.buffer_allocations.push(self.allocation.take().unwrap()));
    }
}
