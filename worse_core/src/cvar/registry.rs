use std::{
    any::{TypeId, type_name},
    collections::HashMap,
    mem,
    sync::{Arc, RwLock},
};

use super::{
    CVar, CVarDesc, CVarError, CVarFlags, CVarFrame, CVarSnapshot, CVarSource, CVarType, CVarValue, StaticCVar,
};

/// Metadata and current state captured together for an inspector.
#[derive(Debug)]
pub struct CVarInfo<'a> {
    pub name: &'a str,
    pub description: &'static str,
    pub rust_type: &'static str,
    pub flags: CVarFlags,
    pub default: &'a CVarValue,
    pub range: Option<&'a (CVarValue, CVarValue)>,
    pub choices: &'a [&'static str],
    pub value: CVarValue,
    pub source: CVarSource,
    pub pending: Option<CVarValue>,
    pub pending_source: Option<CVarSource>,
}

#[derive(Clone)]
pub(super) struct Slot {
    pub value: CVarValue,
    pub source: CVarSource,
}

#[derive(Default)]
pub(super) struct State {
    pub values: Arc<Vec<Slot>>,
    pub pending: HashMap<usize, Slot>,
    started: bool,
}

pub(super) type Shared = Arc<RwLock<State>>;

// Entries never move between slots. Handles retain the definition and index,
// so a typed read never needs the name table.
pub(super) struct Entry {
    pub name: Arc<str>,
    pub index: usize,
    pub default: CVarValue,
    type_id: TypeId,
    rust_type: &'static str,
    description: &'static str,
    flags: CVarFlags,
    range: Option<(CVarValue, CVarValue)>,
    choices: Vec<&'static str>,
}

impl Entry {
    fn new<T: CVarType>(desc: CVarDesc<T>, index: usize) -> Result<Self, CVarError> {
        let name = desc.name;
        if name.split('.').any(|part| part.is_empty()) || name.chars().any(char::is_whitespace) {
            return Err(CVarError::InvalidName(name));
        }

        let range = if let Some((min, max)) = desc.range {
            let (min, max) = (min.encode()?, max.encode()?);
            if !min.finite() || !max.finite() || !min.at_most(&max) {
                return Err(CVarError::InvalidRange(name));
            }
            Some((min, max))
        } else {
            None
        };

        let entry = Self {
            name,
            index,
            default: desc.default.encode()?,
            type_id: TypeId::of::<T>(),
            rust_type: type_name::<T>(),
            description: desc.description,
            flags: desc.flags,
            range,
            choices: T::choices()?,
        };
        entry.validate(&entry.default)?;
        Ok(entry)
    }

    fn validate(&self, value: &CVarValue) -> Result<(), CVarError> {
        if value.kind() != self.default.kind() {
            return Err(CVarError::TypeMismatch(self.name.clone()));
        }
        if !value.finite() || matches!(value, CVarValue::Enum(name) if !self.choices.contains(name)) {
            return Err(CVarError::InvalidValue(self.name.clone()));
        }
        if let Some((min, max)) = &self.range
            && !(min.at_most(value) && value.at_most(max))
        {
            return Err(CVarError::OutOfRange(self.name.clone()));
        }
        Ok(())
    }

    pub(super) fn queue(
        &self,
        shared: &Shared,
        value: CVarValue,
        source: CVarSource,
        owner: bool,
    ) -> Result<(), CVarError> {
        if !owner && self.flags.contains(CVarFlags::READ_ONLY) {
            return Err(CVarError::ReadOnly(self.name.clone()));
        }
        self.validate(&value)?;
        let mut state = shared.write().unwrap();
        if state.started && self.flags.contains(CVarFlags::STARTUP_ONLY) {
            return Err(CVarError::StartupOnly(self.name.clone()));
        }
        state.pending.insert(self.index, Slot { value, source });
        Ok(())
    }

    fn info<'a>(&'a self, state: &State) -> CVarInfo<'a> {
        let current = &state.values[self.index];
        let pending = state.pending.get(&self.index);
        CVarInfo {
            name: &self.name,
            description: self.description,
            rust_type: self.rust_type,
            flags: self.flags,
            default: &self.default,
            range: self.range.as_ref(),
            choices: &self.choices,
            value: current.value.clone(),
            source: current.source,
            pending: pending.map(|s| s.value.clone()),
            pending_source: pending.map(|s| s.source),
        }
    }
}

/// A single owner registers variables and advances frames. Worker threads
/// can keep cloned [`CVar`] handles across frames and queue writes independently.
#[derive(Default)]
pub struct CVarRegistry {
    entries: HashMap<Arc<str>, Arc<Entry>>,
    shared: Shared,
}

impl CVarRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a distinct slot and return its owner handle. Names are case
    /// sensitive and consist of non-empty dot-separated parts without whitespace.
    /// Old snapshots remain valid but cannot access a newly registered slot.
    pub fn register<T: CVarType>(&mut self, desc: CVarDesc<T>) -> Result<CVar<T>, CVarError> {
        self.insert(desc, None)
    }

    /// Bind a static declaration once and return its owner handle. Keep the
    /// returned handle to update a [`CVarFlags::READ_ONLY`] variable.
    /// A failed registration consumes no slot.
    pub fn register_static<T: CVarType>(&mut self, var: &'static StaticCVar<T>) -> Result<CVar<T>, CVarError> {
        self.insert(var.descriptor(), Some(var))
    }

    fn insert<T: CVarType>(
        &mut self,
        desc: CVarDesc<T>,
        var: Option<&'static StaticCVar<T>>,
    ) -> Result<CVar<T>, CVarError> {
        if self.entries.contains_key(&desc.name) {
            return Err(CVarError::DuplicateName(desc.name));
        }
        let entry = Arc::new(Entry::new(desc, self.entries.len())?);
        let owner = CVar::new(entry.clone(), &self.shared, true);

        // Hold publication until the static and its slot are both ready.
        let mut state = self.shared.write().unwrap();
        if let Some(var) = var {
            var.handle
                .set(CVar::new(entry.clone(), &self.shared, false))
                .map_err(|_| CVarError::AlreadyBound(var.name))?;
        }
        Arc::make_mut(&mut state.values).push(Slot {
            value: entry.default.clone(),
            source: CVarSource::Default,
        });
        self.entries.insert(entry.name.clone(), entry);
        Ok(owner)
    }

    fn entry(&self, name: &str) -> Result<&Arc<Entry>, CVarError> {
        self.entries.get(name).ok_or_else(|| CVarError::NotFound(name.into()))
    }

    /// Obtain a non-owner handle. This checks the exact Rust type, including enum identity.
    pub fn find<T: CVarType>(&self, name: &str) -> Result<CVar<T>, CVarError> {
        let entry = self.entry(name)?;
        if entry.type_id != TypeId::of::<T>() {
            return Err(CVarError::TypeMismatch(entry.name.clone()));
        }
        Ok(CVar::new(entry.clone(), &self.shared, false))
    }

    pub fn get_value(&self, name: &str) -> Result<CVarValue, CVarError> {
        let index = self.entry(name)?.index;
        Ok(self.shared.read().unwrap().values[index].value.clone())
    }

    pub fn set_value(&self, name: &str, value: CVarValue) -> Result<(), CVarError> {
        self.entry(name)?.queue(&self.shared, value, CVarSource::Runtime, false)
    }

    pub fn set_str(&self, name: &str, text: &str) -> Result<(), CVarError> {
        self.set_str_from(name, text, CVarSource::Runtime)
    }

    /// Parse an override using the declared type. String contents are preserved verbatim.
    pub fn set_str_from(&self, name: &str, text: &str, source: CVarSource) -> Result<(), CVarError> {
        let entry = self.entry(name)?;
        let value = entry
            .default
            .parse(text, &entry.choices)
            .ok_or_else(|| CVarError::InvalidValue(entry.name.clone()))?;
        entry.queue(&self.shared, value, source, false)
    }

    pub fn reset(&self, name: &str) -> Result<(), CVarError> {
        let entry = self.entry(name)?;
        entry.queue(&self.shared, entry.default.clone(), CVarSource::Default, false)
    }

    pub fn info(&self, name: &str) -> Result<CVarInfo<'_>, CVarError> {
        Ok(self.entry(name)?.info(&self.shared.read().unwrap()))
    }

    /// Return visible variables in name order. An empty prefix lists all visible variables.
    pub fn list_prefix(&self, prefix: &str) -> Vec<CVarInfo<'_>> {
        let state = self.shared.read().unwrap();
        let mut entries: Vec<_> = self
            .entries
            .values()
            .filter(|e| !e.flags.contains(CVarFlags::HIDDEN) && e.name.starts_with(prefix))
            .map(|e| e.info(&state))
            .collect();
        drop(state);
        entries.sort_unstable_by_key(|e| e.name);
        entries
    }

    /// Publish startup overrides and freeze [`CVarFlags::STARTUP_ONLY`] slots
    /// in the same critical section. This can only be done once.
    pub fn finish_startup(&mut self) -> Result<CVarSnapshot, CVarError> {
        if self.shared.read().unwrap().started {
            return Err(CVarError::StartupFinished);
        }
        Ok(self.begin_frame().snapshot)
    }

    /// Publish the entire pending batch. The first call also finishes startup
    /// if [`Self::finish_startup`] was skipped. Writes racing this boundary
    /// fall wholly before or after it.
    pub fn begin_frame(&mut self) -> CVarFrame {
        let mut state = self.shared.write().unwrap();
        state.started = true;
        let State { values, pending, .. } = &mut *state;
        let mut changes = HashMap::with_capacity(pending.len());
        if !pending.is_empty() {
            // Reuse the buffer when no workers still hold the previous frame.
            let slots = Arc::make_mut(values);
            for (index, next) in pending.drain() {
                let previous = mem::replace(&mut slots[index], next);
                if slots[index].value.changed_from(&previous.value) {
                    changes.insert(index, previous.value);
                }
            }
        }
        let snapshot = CVarSnapshot::new(&self.shared, values);
        CVarFrame { snapshot, changes }
    }

    /// Capture the current values without publishing any queued writes.
    pub fn snapshot(&self) -> CVarSnapshot {
        CVarSnapshot::new(&self.shared, &self.shared.read().unwrap().values)
    }
}
