//! Typed engine variables with frame-boundary publication.
//!
//! Register variables explicitly, apply startup overrides, then call
//! [`CVarRegistry::finish_startup`] before creating the systems that use them.
//! The registry owns publication. Cloned handles can queue writes from any
//! thread. A successful write replaces the previous pending value for its slot.
//!
//! ```
//! use worse_core::cvar::{CVarDesc, CVarFlags, CVarRegistry, CVarSource, StaticCVar};
//!
//! static EXPOSURE: StaticCVar<f32> = StaticCVar::new("r.exposure", 1.0)
//!     .range(0.0, 20.0)
//!     .description("Exposure multiplier");
//!
//! let mut vars = CVarRegistry::new();
//! vars.register_static(&EXPOSURE)?;
//! let validation = vars.register(
//!     CVarDesc::new("rhi.validation", false).flags(CVarFlags::STARTUP_ONLY),
//! )?;
//! vars.set_str_from("rhi.validation", "true", CVarSource::CommandLine)?;
//! let initial = vars.finish_startup()?;
//! assert!(initial.get(&validation));
//!
//! let exposure = vars.find::<f32>("r.exposure")?;
//! exposure.set(2.0)?;
//! assert_eq!(EXPOSURE.get(), 1.0);
//!
//! let frame = vars.begin_frame();
//! assert_eq!(frame.change(&EXPOSURE).unwrap().old, 1.0);
//! assert_eq!(frame.snapshot().get(&exposure), 2.0);
//! assert_eq!(initial.get(&exposure), 1.0);
//! # Ok::<(), worse_core::cvar::CVarError>(())
//! ```
//!
//! [`CVar::get`] follows the latest publication. Pass a cloned [`CVarSnapshot`]
//! to work that can outlive the frame. Snapshot reads take no locks. Changes
//! report requested values so resource creation and failure handling stay
//! with the subsystem that owns the resource.

mod handle;
mod registry;
mod snapshot;
mod value;

use std::sync::Arc;

pub use handle::{CVar, CVarDesc, StaticCVar};
pub use registry::{CVarInfo, CVarRegistry};
pub use snapshot::{CVarChange, CVarFrame, CVarSnapshot};
pub use value::{CVarEnum, CVarKind, CVarNumber, CVarType, CVarValue};

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct CVarFlags: u8 {
        /// Only the owner handle returned by registration can write.
        const READ_ONLY = 1 << 0;
        /// No writes, including resets and owner writes, after startup.
        const STARTUP_ONLY = 1 << 1;
        /// Eligible for persistence by a configuration writer.
        const ARCHIVE = 1 << 2;
        /// Omit from [`CVarRegistry::list_prefix`]. Exact lookup still works.
        const HIDDEN = 1 << 3;
    }
}

/// Provenance for inspectors. Overrides take effect in application order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CVarSource {
    Default,
    Project,
    User,
    Environment,
    CommandLine,
    Runtime,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum CVarError {
    #[error("invalid CVar name {0:?}")]
    InvalidName(Arc<str>),
    #[error("duplicate CVar {0}")]
    DuplicateName(Arc<str>),
    #[error("unknown CVar {0}")]
    NotFound(Arc<str>),
    #[error("static CVar {0} is already bound to a registry")]
    AlreadyBound(&'static str),
    #[error("static CVar {0} has not been registered")]
    NotRegistered(&'static str),
    #[error("wrong type for CVar {0}")]
    TypeMismatch(Arc<str>),
    #[error("invalid value for CVar {0}")]
    InvalidValue(Arc<str>),
    #[error("invalid or missing enum variant in {0}")]
    InvalidEnum(&'static str),
    #[error("invalid range for CVar {0}")]
    InvalidRange(Arc<str>),
    #[error("value outside the range of CVar {0}")]
    OutOfRange(Arc<str>),
    #[error("CVar {0} is read-only")]
    ReadOnly(Arc<str>),
    #[error("CVar {0} can only be changed during startup")]
    StartupOnly(Arc<str>),
    #[error("startup has already finished")]
    StartupFinished,
    #[error("CVar belongs to another registry")]
    ForeignRegistry,
    #[error("CVar {0} was registered after this snapshot")]
    NotInSnapshot(Arc<str>),
}
