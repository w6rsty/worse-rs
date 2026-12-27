use std::{collections::HashMap, sync::Arc};

use super::{
    CVar, CVarError, CVarType, CVarValue,
    registry::{Shared, Slot},
};

/// A cheap, immutable view of one publication. Reads use a slot index and
/// never consult the live state or name table.
#[derive(Clone)]
pub struct CVarSnapshot {
    origin: Shared,
    values: Arc<Vec<Slot>>,
}

impl CVarSnapshot {
    pub(super) fn new(shared: &Shared, values: &Arc<Vec<Slot>>) -> Self {
        Self {
            origin: shared.clone(),
            values: values.clone(),
        }
    }

    /// # Panics
    /// Panics for a foreign handle or a variable registered after this snapshot.
    /// Use [`Self::try_get`] when mixing registries or loading modules at runtime.
    pub fn get<T: CVarType>(&self, var: &CVar<T>) -> T {
        self.try_get(var).expect("CVar must belong to this snapshot")
    }

    pub fn try_get<T: CVarType>(&self, var: &CVar<T>) -> Result<T, CVarError> {
        if !Arc::ptr_eq(&self.origin, &var.shared) {
            return Err(CVarError::ForeignRegistry);
        }
        let slot = self
            .values
            .get(var.entry.index)
            .ok_or_else(|| CVarError::NotInSnapshot(var.entry.name.clone()))?;
        Ok(T::decode(&slot.value))
    }
}

/// A single value transition, after coalescing all writes to the same variable.
#[derive(Debug, Clone, PartialEq)]
pub struct CVarChange<T> {
    pub old: T,
    pub new: T,
}

/// Result of [`super::CVarRegistry::begin_frame`]. Only values that actually
/// changed are reported, even if an override updated their source.
/// Float changes compare bits so switching between `0.0` and `-0.0` is observable.
pub struct CVarFrame {
    pub(super) snapshot: CVarSnapshot,
    pub(super) changes: HashMap<usize, CVarValue>,
}

impl CVarFrame {
    pub fn snapshot(&self) -> &CVarSnapshot {
        &self.snapshot
    }

    pub fn changed<T: CVarType>(&self, var: &CVar<T>) -> bool {
        Arc::ptr_eq(&self.snapshot.origin, &var.shared) && self.changes.contains_key(&var.entry.index)
    }

    pub fn change<T: CVarType>(&self, var: &CVar<T>) -> Option<CVarChange<T>> {
        if !Arc::ptr_eq(&self.snapshot.origin, &var.shared) {
            return None;
        }
        let old = self.changes.get(&var.entry.index)?;
        Some(CVarChange {
            old: T::decode(old),
            new: self.snapshot.get(var),
        })
    }
}
