use std::{
    marker::PhantomData,
    ops::Deref,
    sync::{Arc, OnceLock},
};

use super::{
    CVarError, CVarFlags, CVarNumber, CVarSource, CVarType,
    registry::{Entry, Shared},
};

/// Registration settings. Names may be generated at runtime.
#[derive(Clone, Debug)]
pub struct CVarDesc<T> {
    pub(super) name: Arc<str>,
    pub(super) default: T,
    pub(super) range: Option<(T, T)>,
    pub(super) description: &'static str,
    pub(super) flags: CVarFlags,
}

impl<T: CVarType> CVarDesc<T> {
    pub fn new(name: impl Into<Arc<str>>, default: T) -> Self {
        Self {
            name: name.into(),
            default,
            range: None,
            description: "",
            flags: CVarFlags::empty(),
        }
    }

    pub fn description(mut self, description: &'static str) -> Self {
        self.description = description;
        self
    }

    pub fn flags(mut self, flags: CVarFlags) -> Self {
        self.flags = flags;
        self
    }

    /// Both endpoints are included. Invalid defaults and bounds fail registration.
    pub fn range(mut self, min: T, max: T) -> Self
    where
        T: CVarNumber,
    {
        self.range = Some((min, max));
        self
    }
}

/// A typed, thread-safe handle to one slot. Clones retain the same write access.
#[derive(Clone)]
pub struct CVar<T> {
    pub(super) entry: Arc<Entry>,
    pub(super) shared: Shared,
    owner: bool,
    marker: PhantomData<T>,
}

impl<T: CVarType> CVar<T> {
    pub(super) fn new(entry: Arc<Entry>, shared: &Shared, owner: bool) -> Self {
        Self {
            entry,
            shared: shared.clone(),
            owner,
            marker: PhantomData,
        }
    }

    pub fn name(&self) -> &str {
        &self.entry.name
    }

    /// Read the latest committed value, or the default before startup commits.
    pub fn get(&self) -> T {
        let state = self.shared.read().unwrap();
        T::decode(&state.values[self.entry.index].value)
    }

    pub fn pending(&self) -> Option<T> {
        let state = self.shared.read().unwrap();
        state.pending.get(&self.entry.index).map(|slot| T::decode(&slot.value))
    }

    pub fn default_value(&self) -> T {
        T::decode(&self.entry.default)
    }

    /// Queue a value for the next publication. Failed writes leave pending data intact.
    pub fn set(&self, value: T) -> Result<(), CVarError> {
        self.entry
            .queue(&self.shared, value.encode()?, CVarSource::Runtime, self.owner)
    }

    pub fn reset(&self) -> Result<(), CVarError> {
        self.entry.queue(
            &self.shared,
            self.entry.default.clone(),
            CVarSource::Default,
            self.owner,
        )
    }
}

/// A module-level declaration bound once by [`super::CVarRegistry::register_static`].
///
/// After registration the static and [`Self::try_handle`] have the same write
/// access as [`super::CVarRegistry::find`]. For [`CVarFlags::READ_ONLY`], only
/// the handle returned by registration and its clones can write.
/// Dereferencing before registration panics. Use [`Self::try_handle`] for optional systems.
/// Keep the registry alive to publish writes for the lifetime of the module.
/// For non-const defaults such as strings, wrap the declaration in a
/// [`std::sync::LazyLock`].
pub struct StaticCVar<T> {
    pub(super) name: &'static str,
    default: T,
    range: Option<(T, T)>,
    description: &'static str,
    flags: CVarFlags,
    pub(super) handle: OnceLock<CVar<T>>,
}

impl<T: CVarType> StaticCVar<T> {
    pub const fn new(name: &'static str, default: T) -> Self {
        Self {
            name,
            default,
            range: None,
            description: "",
            flags: CVarFlags::empty(),
            handle: OnceLock::new(),
        }
    }

    pub const fn description(mut self, description: &'static str) -> Self {
        self.description = description;
        self
    }

    pub const fn flags(mut self, flags: CVarFlags) -> Self {
        self.flags = flags;
        self
    }

    pub const fn range(mut self, min: T, max: T) -> Self
    where
        T: CVarNumber,
    {
        self.range = Some((min, max));
        self
    }

    /// Reuse the declaration in an isolated registry without binding the static.
    pub fn descriptor(&self) -> CVarDesc<T> {
        CVarDesc {
            name: self.name.into(),
            default: self.default.clone(),
            range: self.range.clone(),
            description: self.description,
            flags: self.flags,
        }
    }

    pub fn try_handle(&self) -> Result<&CVar<T>, CVarError> {
        self.handle.get().ok_or(CVarError::NotRegistered(self.name))
    }
}

impl<T: CVarType> Deref for StaticCVar<T> {
    type Target = CVar<T>;

    fn deref(&self) -> &Self::Target {
        self.try_handle().expect("register the static CVar before use")
    }
}
