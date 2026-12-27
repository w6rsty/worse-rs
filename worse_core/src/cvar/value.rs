use std::{fmt, sync::Arc};

use super::CVarError;

/// Storage type for inspectors. Use [`super::CVarInfo::choices`] for enum names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CVarKind {
    Bool,
    I32,
    U32,
    F32,
    String,
    Enum,
}

/// Values exposed to the console, configuration loaders and inspectors.
#[derive(Clone, Debug, PartialEq)]
pub enum CVarValue {
    Bool(bool),
    I32(i32),
    U32(u32),
    F32(f32),
    String(Arc<str>),
    Enum(&'static str),
}

impl fmt::Display for CVarValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bool(v) => v.fmt(f),
            Self::I32(v) => v.fmt(f),
            Self::U32(v) => v.fmt(f),
            Self::F32(v) => v.fmt(f),
            Self::String(v) => f.write_str(v),
            Self::Enum(v) => f.write_str(v),
        }
    }
}

impl CVarValue {
    pub fn kind(&self) -> CVarKind {
        match self {
            Self::Bool(_) => CVarKind::Bool,
            Self::I32(_) => CVarKind::I32,
            Self::U32(_) => CVarKind::U32,
            Self::F32(_) => CVarKind::F32,
            Self::String(_) => CVarKind::String,
            Self::Enum(_) => CVarKind::Enum,
        }
    }

    pub(super) fn parse(&self, text: &str, choices: &[&'static str]) -> Option<Self> {
        let trimmed = text.trim();
        match self {
            Self::Bool(_) => match trimmed {
                "1" | "true" => Some(Self::Bool(true)),
                "0" | "false" => Some(Self::Bool(false)),
                _ => None,
            },
            Self::I32(_) => trimmed.parse().ok().map(Self::I32),
            Self::U32(_) => trimmed.parse().ok().map(Self::U32),
            Self::F32(_) => trimmed.parse().ok().map(Self::F32),
            Self::String(_) => Some(Self::String(text.into())),
            Self::Enum(_) => choices.iter().copied().find(|&name| name == trimmed).map(Self::Enum),
        }
    }

    pub(super) fn changed_from(&self, previous: &Self) -> bool {
        match (self, previous) {
            (Self::F32(new), Self::F32(old)) => new.to_bits() != old.to_bits(),
            _ => self != previous,
        }
    }

    pub(super) fn finite(&self) -> bool {
        !matches!(self, Self::F32(v) if !v.is_finite())
    }

    pub(super) fn at_most(&self, upper: &Self) -> bool {
        match (self, upper) {
            (Self::I32(a), Self::I32(b)) => a <= b,
            (Self::U32(a), Self::U32(b)) => a <= b,
            (Self::F32(a), Self::F32(b)) => a <= b,
            _ => false,
        }
    }
}

/// Implement this for a fieldless enum to use it as a typed CVar. Names are
/// case sensitive. Each name and each value must occur only once.
///
/// ```
/// use worse_core::cvar::{CVarDesc, CVarEnum, CVarRegistry};
///
/// #[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// enum Mode { Fifo, Mailbox }
///
/// impl CVarEnum for Mode {
///     const VARIANTS: &'static [(&'static str, Self)] = &[
///         ("fifo", Self::Fifo),
///         ("mailbox", Self::Mailbox),
///     ];
/// }
///
/// let mut vars = CVarRegistry::new();
/// let mode = vars.register(CVarDesc::new("r.present_mode", Mode::Mailbox))?;
/// vars.set_str("r.present_mode", "fifo")?;
/// vars.finish_startup()?;
/// assert_eq!(mode.get(), Mode::Fifo);
/// # Ok::<(), worse_core::cvar::CVarError>(())
/// ```
pub trait CVarEnum: Copy + Eq + Send + Sync + 'static {
    const VARIANTS: &'static [(&'static str, Self)];
}

/// Supported Rust types are `bool`, `i32`, `u32`, `f32`, `String`,
/// `Arc<str>` and implementations of [`CVarEnum`].
pub trait CVarType: private::Codec + Clone + Send + Sync + 'static {}

impl<T: private::Codec + Clone + Send + Sync + 'static> CVarType for T {}

/// Types that can declare an inclusive range.
pub trait CVarNumber: CVarType + Copy {}
impl CVarNumber for i32 {}
impl CVarNumber for u32 {}
impl CVarNumber for f32 {}

// Keep encode and decode paired. Only validated values of the handle's exact
// Rust type enter a slot, even when several enums have the same spelling.
mod private {
    use super::*;

    pub trait Codec: Sized {
        fn encode(self) -> Result<CVarValue, CVarError>;
        fn decode(value: &CVarValue) -> Self;

        fn choices() -> Result<Vec<&'static str>, CVarError> {
            Ok(Vec::new())
        }
    }

    macro_rules! scalar {
        ($ty:ty, $variant:ident) => {
            impl Codec for $ty {
                fn encode(self) -> Result<CVarValue, CVarError> {
                    Ok(CVarValue::$variant(self))
                }

                fn decode(value: &CVarValue) -> Self {
                    let CVarValue::$variant(v) = value else {
                        unreachable!("slot type mismatch")
                    };
                    v.clone()
                }
            }
        };
    }

    scalar!(bool, Bool);
    scalar!(i32, I32);
    scalar!(u32, U32);
    scalar!(f32, F32);
    scalar!(Arc<str>, String);

    impl Codec for String {
        fn encode(self) -> Result<CVarValue, CVarError> {
            Ok(CVarValue::String(self.into()))
        }

        fn decode(value: &CVarValue) -> Self {
            let CVarValue::String(v) = value else {
                unreachable!("slot type mismatch")
            };
            v.to_string()
        }
    }

    impl<T: CVarEnum> Codec for T {
        fn encode(self) -> Result<CVarValue, CVarError> {
            T::VARIANTS
                .iter()
                .find(|(_, value)| *value == self)
                .map(|&(name, _)| CVarValue::Enum(name))
                .ok_or(CVarError::InvalidEnum(std::any::type_name::<T>()))
        }

        fn decode(value: &CVarValue) -> Self {
            let CVarValue::Enum(name) = value else {
                unreachable!("slot type mismatch")
            };
            T::VARIANTS
                .iter()
                .find(|(key, _)| key == name)
                .expect("validated enum name")
                .1
        }

        fn choices() -> Result<Vec<&'static str>, CVarError> {
            let mut names = Vec::with_capacity(T::VARIANTS.len());
            for (index, &(name, value)) in T::VARIANTS.iter().enumerate() {
                if name.is_empty()
                    || name.trim() != name
                    || T::VARIANTS[..index].iter().any(|&(k, v)| k == name || v == value)
                {
                    return Err(CVarError::InvalidEnum(std::any::type_name::<T>()));
                }
                names.push(name);
            }
            Ok(names)
        }
    }
}
