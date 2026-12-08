//! The in-memory representation of values shared by generated code and the runtime.

/// A scalar as stored in JIT memory: the JIT's equivalent of `VmScalar`.
///
/// Unlike `VmScalar`, this is plain data, so generated code can copy it without calling into
/// Rust. Values that own data (temporary strings and extern functions) are instead indices into
/// tables in [`JitState`](super::state::JitState).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Slot {
    /// One of the constants in [`tag`].
    pub tag: u32,
    /// The field of a [`tag::ENTITY_FIELD`]. Zero for every other tag.
    pub aux: u32,
    /// The payload, see [`tag`].
    pub bits: u64,
}

const _: () = assert!(size_of::<Slot>() == 16);

impl Slot {
    /// The zero word, `VmScalar::Void`.
    pub const VOID: Self = Self::new(tag::VOID, 0);

    pub const fn new(tag: u32, bits: u64) -> Self {
        Self { tag, aux: 0, bits }
    }
}

/// The kinds of [`Slot`]. Each documents what its [`Slot::bits`] holds.
///
/// The two representations of strings (and of functions) have adjacent tags, so that generated
/// code can check for either with one comparison.
pub(crate) mod tag {
    /// `VmScalar::Void`. The payload is zero.
    pub const VOID: u32 = 0;
    /// `VmScalar::Float`: the float's bits.
    pub const FLOAT: u32 = 1;
    /// `VmScalar::String(StringRef::Id)`: the string table offset, as an `i32`.
    pub const STRING_ID: u32 = 2;
    /// `VmScalar::String(StringRef::Temp)`: an index into the temporary string table.
    pub const STRING_TEMP: u32 = 3;
    /// `VmScalar::Entity`: the entity handle, or zero for `None`.
    pub const ENTITY: u32 = 4;
    /// `VmScalar::Field`: the field offset, as an `i32`.
    pub const FIELD: u32 = 5;
    /// `VmScalar::Function(VmFunctionRef::Ptr)`: the function index, as an `i32`.
    pub const FUNC_INDEX: u32 = 6;
    /// `VmScalar::Function(VmFunctionRef::Extern)`: an index into the extern function table.
    pub const FUNC_EXTERN: u32 = 7;
    /// `VmScalar::Global`: the global's address, as an `i32`.
    pub const GLOBAL_PTR: u32 = 8;
    /// `VmScalar::EntityField`: the entity handle (or zero), with the field offset in
    /// [`Slot::aux`](super::Slot::aux).
    pub const ENTITY_FIELD: u32 = 9;
    /// `VmScalar::Bits`: the untyped word.
    pub const BITS: u32 = 10;
}
