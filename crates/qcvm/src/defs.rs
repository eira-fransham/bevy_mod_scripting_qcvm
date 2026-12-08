//! The globals, fields and builtins that a host knows about (see [`QcDefs`]).

use std::{fmt, marker::PhantomData, sync::Arc};

use crate::{Address, BuiltinAddress, Type, VectorField};

/// The globals, fields and builtins that a host knows about, e.g. those of a `defs.qc` such as
/// Quake 1's `progdefs.q1`, or those added by an engine extension.
///
/// This is object-safe so that hosts can choose (and compose, see [`ExtensionDefs`]) the defs of
/// each VM at runtime. Defs backed by [`Address`] and [`BuiltinAddress`] enums can use
/// [`AddrDefs`], and defs that only number builtins can use [`BuiltinListDefs`].
pub trait QcDefs: Send + Sync + 'static {
    /// The CRC of the `progdefs.h` generated from these defs, which `progs.dat`s compiled against
    /// them carry. `progs.dat`s with a different CRC are rejected when loading, as their global
    /// and field layout is incompatible.
    ///
    /// This is `None` for defs that don't fix the global and field layout, such as those that
    /// only add builtins to other defs. Loading a `progs.dat` with such defs accepts any CRC.
    fn crc(&self) -> Option<i32>;

    /// The global at `offset` that has type `ty` (see [`Address::from_u16_typed`]).
    fn global(&self, offset: u16, ty: Type) -> Option<ErasedAddrInfo>;

    /// The global named `name` (see [`Address::from_name`]).
    fn global_by_name(&self, name: &str) -> Option<ErasedAddrInfo>;

    /// Every global in the defs, including the components of vectors (see
    /// [`strum::VariantArray::VARIANTS`]).
    fn globals(&self) -> Vec<ErasedAddrInfo>;

    /// The entity field at `offset` that has type `ty` (see [`Address::from_u16_typed`]).
    fn field(&self, offset: u16, ty: Type) -> Option<ErasedAddrInfo>;

    /// The entity field named `name` (see [`Address::from_name`]).
    fn field_by_name(&self, name: &str) -> Option<ErasedAddrInfo>;

    /// The canonical name of builtin number `number`, if it is known to the defs (see
    /// [`BuiltinAddress::from_number`]).
    fn builtin_name(&self, number: u32) -> Option<&'static str>;

    /// Every builtin known to the defs, as `(number, canonical name)`.
    fn builtins(&self) -> Vec<(u32, &'static str)>;
}

impl fmt::Debug for dyn QcDefs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QcDefs")
            .field("crc", &self.crc())
            .finish_non_exhaustive()
    }
}

/// A global or field address known to a [`QcDefs`], with the information that [`Address`]
/// provides for typed addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ErasedAddrInfo {
    /// The offset of the address (see [`Address::to_u16`]).
    pub offset: u16,
    /// The name of the address (see [`Address::name`]).
    pub name: &'static str,
    /// The type of values at the address (see [`Address::type_`]).
    pub type_: Type,
    /// For components of vectors, the offset of the vector, and otherwise `offset` (see
    /// [`Address::vector_field_or_scalar`]).
    pub vector_root: u16,
    /// For components of vectors, which component this is, and otherwise
    /// [`VectorField::XOrScalar`] (see [`Address::vector_field_or_scalar`]).
    pub vector_field: VectorField,
}

impl ErasedAddrInfo {
    /// The information about the typed address `addr`.
    pub fn new<A: Address>(addr: &A) -> Self {
        let (root, field) = addr.vector_field_or_scalar();
        Self {
            offset: addr.to_u16(),
            name: addr.name(),
            type_: addr.type_(),
            vector_root: root.to_u16(),
            vector_field: field,
        }
    }
}

/// [`QcDefs`] backed by the address enums `G` (globals), `F` (fields) and `B` (builtins).
///
/// Use [`EmptyAddress`](crate::EmptyAddress) for any of them that the defs don't have.
pub struct AddrDefs<G, F, B> {
    crc: Option<i32>,
    _addrs: PhantomData<Addrs<G, F, B>>,
}

/// The address types of an [`AddrDefs`], which it doesn't store any of.
type Addrs<G, F, B> = fn() -> (G, F, B);

impl<G, F, B> AddrDefs<G, F, B> {
    /// Defs with the CRC `crc` (see [`QcDefs::crc`]).
    pub const fn new(crc: Option<i32>) -> Self {
        Self {
            crc,
            _addrs: PhantomData,
        }
    }
}

impl<G, F, B> fmt::Debug for AddrDefs<G, F, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AddrDefs").field("crc", &self.crc).finish()
    }
}

impl<G, F, B> Clone for AddrDefs<G, F, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<G, F, B> Copy for AddrDefs<G, F, B> {}

impl<G, F, B> QcDefs for AddrDefs<G, F, B>
where
    G: Address,
    F: Address,
    B: BuiltinAddress,
{
    fn crc(&self) -> Option<i32> {
        self.crc
    }

    fn global(&self, offset: u16, ty: Type) -> Option<ErasedAddrInfo> {
        G::from_u16_typed(offset, ty).map(|addr| ErasedAddrInfo::new(&addr))
    }

    fn global_by_name(&self, name: &str) -> Option<ErasedAddrInfo> {
        G::from_name(name).map(|addr| ErasedAddrInfo::new(&addr))
    }

    fn globals(&self) -> Vec<ErasedAddrInfo> {
        G::VARIANTS.iter().map(ErasedAddrInfo::new).collect()
    }

    fn field(&self, offset: u16, ty: Type) -> Option<ErasedAddrInfo> {
        F::from_u16_typed(offset, ty).map(|addr| ErasedAddrInfo::new(&addr))
    }

    fn field_by_name(&self, name: &str) -> Option<ErasedAddrInfo> {
        F::from_name(name).map(|addr| ErasedAddrInfo::new(&addr))
    }

    fn builtin_name(&self, number: u32) -> Option<&'static str> {
        B::from_number(number).map(|addr| addr.name())
    }

    fn builtins(&self) -> Vec<(u32, &'static str)> {
        B::VARIANTS
            .iter()
            .map(|addr| (addr.number(), addr.name()))
            .collect()
    }
}

/// [`QcDefs`] that only number builtins, e.g. those added by an engine extension.
///
/// These have no globals or fields, and no CRC.
#[derive(Debug, Clone, Copy)]
pub struct BuiltinListDefs(pub &'static [(u32, &'static str)]);

impl QcDefs for BuiltinListDefs {
    fn crc(&self) -> Option<i32> {
        None
    }

    fn global(&self, _: u16, _: Type) -> Option<ErasedAddrInfo> {
        None
    }

    fn global_by_name(&self, _: &str) -> Option<ErasedAddrInfo> {
        None
    }

    fn globals(&self) -> Vec<ErasedAddrInfo> {
        Vec::new()
    }

    fn field(&self, _: u16, _: Type) -> Option<ErasedAddrInfo> {
        None
    }

    fn field_by_name(&self, _: &str) -> Option<ErasedAddrInfo> {
        None
    }

    fn builtin_name(&self, number: u32) -> Option<&'static str> {
        self.0
            .iter()
            .find(|&&(n, _)| n == number)
            .map(|&(_, name)| name)
    }

    fn builtins(&self) -> Vec<(u32, &'static str)> {
        self.0.to_vec()
    }
}

/// Base defs combined with the defs of any number of extensions.
///
/// Lookups ask the base defs first and then each extension in order, returning the first match.
/// The CRC is the base defs' CRC.
// TODO: Index the combined defs up front if iterating them ever shows up in profiles.
#[derive(Debug, Clone)]
pub struct ExtensionDefs {
    /// The defs that the extensions add to, which decide the CRC.
    pub base: Arc<dyn QcDefs>,
    /// The defs of each extension, in lookup order.
    pub extensions: Vec<&'static dyn QcDefs>,
}

impl ExtensionDefs {
    /// `base` with no extensions.
    pub fn new(base: Arc<dyn QcDefs>) -> Self {
        Self {
            base,
            extensions: Vec::new(),
        }
    }

    fn all(&self) -> impl Iterator<Item = &dyn QcDefs> {
        std::iter::once(&*self.base).chain(self.extensions.iter().copied())
    }
}

impl QcDefs for ExtensionDefs {
    fn crc(&self) -> Option<i32> {
        self.base.crc()
    }

    fn global(&self, offset: u16, ty: Type) -> Option<ErasedAddrInfo> {
        self.all().find_map(|defs| defs.global(offset, ty))
    }

    fn global_by_name(&self, name: &str) -> Option<ErasedAddrInfo> {
        self.all().find_map(|defs| defs.global_by_name(name))
    }

    fn globals(&self) -> Vec<ErasedAddrInfo> {
        self.all().flat_map(|defs| defs.globals()).collect()
    }

    fn field(&self, offset: u16, ty: Type) -> Option<ErasedAddrInfo> {
        self.all().find_map(|defs| defs.field(offset, ty))
    }

    fn field_by_name(&self, name: &str) -> Option<ErasedAddrInfo> {
        self.all().find_map(|defs| defs.field_by_name(name))
    }

    fn builtin_name(&self, number: u32) -> Option<&'static str> {
        self.all().find_map(|defs| defs.builtin_name(number))
    }

    fn builtins(&self) -> Vec<(u32, &'static str)> {
        self.all().flat_map(|defs| defs.builtins()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static BASE: BuiltinListDefs = BuiltinListDefs(&[(1, "makevectors"), (60, "base_sin")]);
    static EXT_A: BuiltinListDefs = BuiltinListDefs(&[(60, "sin"), (99, "checkextension")]);
    static EXT_B: BuiltinListDefs = BuiltinListDefs(&[(99, "other"), (218, "bitshift")]);

    struct WithCrc;

    impl QcDefs for WithCrc {
        fn crc(&self) -> Option<i32> {
            Some(5927)
        }
        fn global(&self, _: u16, _: Type) -> Option<ErasedAddrInfo> {
            None
        }
        fn global_by_name(&self, _: &str) -> Option<ErasedAddrInfo> {
            None
        }
        fn globals(&self) -> Vec<ErasedAddrInfo> {
            Vec::new()
        }
        fn field(&self, _: u16, _: Type) -> Option<ErasedAddrInfo> {
            None
        }
        fn field_by_name(&self, _: &str) -> Option<ErasedAddrInfo> {
            None
        }
        fn builtin_name(&self, number: u32) -> Option<&'static str> {
            BASE.builtin_name(number)
        }
        fn builtins(&self) -> Vec<(u32, &'static str)> {
            BASE.builtins()
        }
    }

    #[test]
    fn extension_defs_prefer_base_then_extensions_in_order() {
        let defs = ExtensionDefs {
            base: Arc::new(WithCrc),
            extensions: vec![&EXT_A, &EXT_B],
        };

        assert_eq!(defs.crc(), Some(5927));
        assert_eq!(defs.builtin_name(1), Some("makevectors"));
        assert_eq!(defs.builtin_name(60), Some("base_sin"));
        assert_eq!(defs.builtin_name(99), Some("checkextension"));
        assert_eq!(defs.builtin_name(218), Some("bitshift"));
        assert_eq!(defs.builtin_name(5), None);
        assert_eq!(
            defs.builtins(),
            [
                (1, "makevectors"),
                (60, "base_sin"),
                (60, "sin"),
                (99, "checkextension"),
                (99, "other"),
                (218, "bitshift"),
            ]
        );
    }

    #[test]
    fn extension_defs_crc_is_the_base_crc() {
        let defs = ExtensionDefs {
            base: Arc::new(BASE),
            extensions: vec![&WithCrc],
        };
        assert_eq!(defs.crc(), None);
    }
}
