//! Resource ownership for a renderer using RHI commands directly.
//!
//! Dropping an image invalidates its descriptor handles immediately. To release
//! GPU resources, submit all commands that use them, signal the device completion
//! timeline and call [`Device::schedule_releases`] with that signal value.
//! After completion, call [`Device::collect_completed_releases`] before reusing placed memory.
//!
//! ```no_run
//! use worse_render::Device;
//! use worse_rhi::core::{CmdFrame, StageFlags};
//!
//! let device = Device::new(Default::default(), Default::default())?;
//! let commands = CmdFrame::new(device.core_device().main_queue(), "frame").wait_and_reset().begin();
//! let encoder = commands.bump_encoder();
//! encoder.bind_descriptor_heap(device.image_heap_binding());
//! let finish = device.completion_timeline().sync_point(1, StageFlags::ALL_COMMANDS);
//! commands.batch([encoder.finish()], [], [finish]);
//! let pending = commands.end_and_submit(finish);
//! device.schedule_releases(1);
//! let _available = pending.wait_and_reset();
//! device.collect_completed_releases();
//! # Ok::<(), worse_render::DeviceError>(())
//! ```

mod buffer;
mod device;
mod image;

pub use buffer::Buffer;
pub use device::{Device, DeviceError, ReleaseBatch, ResourceManagerSet, ResourceManagers};
pub use image::Image;
pub use worse_rhi::{
    ImageCreateFlags, ImageView,
    descriptor::{DescriptorHandle, DescriptorIndex},
};

// use crate::asset::Handle;
// use slang_inline::{SlangSource, slang_inline};
// use worse_core::color::Color;

// #[derive(Debug, Clone, Default, PartialEq)]
// pub enum UvChannel {
//     #[default]
//     Uv0,
//     Uv1,
// }

// // pub struct StandardMaterial {
// //     base_color: Color,
// //     base_color_uv_channel: UvChannel,
// //     base_color_texture: Option<Handle>,
// // }
