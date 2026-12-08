//! Global memory for compiled QuakeC, and the tables that [`Slot`]s index into.

use std::{
    cell::{Cell, RefCell},
    sync::Arc,
};

use parking_lot::{ReentrantMutex, ReentrantMutexGuard};

use super::abi::{Slot, tag};
use crate::{
    QcString,
    load::Progs,
    progs::{Ptr, StringRef, VmFunctionRef, VmScalar},
    userdata::ErasedFunction,
};

/// The JIT's equivalent of `GlobalValues`, plus the values that [`Slot`]s refer to by index.
///
/// Like `GlobalRegistry`, this is behind a re-entrant lock, since builtins can call back into
/// QuakeC (or into [`QcVm::set_global`](crate::QcVm::set_global)) while it runs. Globals are
/// `Cell`s so that generated code can read and write them through raw pointers while Rust code
/// holds shared references: nothing ever holds a `&mut` to them.
#[derive(Debug)]
pub(crate) struct JitState {
    inner: ReentrantMutex<Inner>,
}

#[derive(Debug)]
pub(crate) struct Inner {
    globals: Box<[Cell<Slot>]>,
    /// The values of [`tag::STRING_TEMP`] slots.
    temp_strings: RefCell<Vec<QcString>>,
    /// The values of [`tag::FUNC_EXTERN`] slots.
    extern_functions: RefCell<Vec<Arc<dyn ErasedFunction>>>,
}

impl JitState {
    /// Creates the state with the current values of `progs`' globals.
    pub(crate) fn new(progs: &Progs) -> anyhow::Result<Self> {
        let inner = Inner {
            globals: Box::default(),
            temp_strings: RefCell::default(),
            extern_functions: RefCell::default(),
        };

        let globals = (0..progs.globals.len())
            .map(|i| Ok(Cell::new(inner.to_slot(progs.globals.get_value(i)?)?)))
            .collect::<anyhow::Result<_>>()?;

        Ok(Self {
            inner: ReentrantMutex::new(Inner { globals, ..inner }),
        })
    }

    /// Locks the state for the current thread, for the duration of a call into QuakeC.
    pub(crate) fn lock(&self) -> ReentrantMutexGuard<'_, Inner> {
        self.inner.lock()
    }
}

impl Inner {
    /// The global slots, for generated code to access by offset.
    pub(crate) fn globals(&self) -> &[Cell<Slot>] {
        &self.globals
    }

    pub(crate) fn global(&self, index: usize) -> anyhow::Result<VmScalar> {
        self.to_scalar(self.global_cell(index)?.get())
    }

    pub(crate) fn set_global(&self, index: usize, value: VmScalar) -> anyhow::Result<()> {
        let slot = self.to_slot(value)?;
        self.global_cell(index)?.set(slot);
        Ok(())
    }

    fn global_cell(&self, index: usize) -> anyhow::Result<&Cell<Slot>> {
        self.globals
            .get(index)
            .ok_or_else(|| anyhow::format_err!("Global {index} is out of range"))
    }

    /// Resets every global to its value in the `progs.dat`.
    pub(crate) fn reset_globals(&self, progs: &Progs) -> anyhow::Result<()> {
        for (index, cell) in self.globals.iter().enumerate() {
            cell.set(self.to_slot(progs.globals.initial(index)?.clone())?);
        }
        Ok(())
    }

    /// Converts a value to its JIT representation, adding it to the tables if needed.
    pub(crate) fn to_slot(&self, value: VmScalar) -> anyhow::Result<Slot> {
        let int = |ptr: Ptr| u64::from(ptr.0 as u32);
        let entity = |ent: crate::EntityRef| ent.map_or(0, |handle| handle.get());

        Ok(match value {
            VmScalar::Void => Slot::VOID,
            VmScalar::Float(f) => Slot::new(tag::FLOAT, f.to_bits().into()),
            VmScalar::Entity(ent) => Slot::new(tag::ENTITY, entity(ent)),
            VmScalar::String(StringRef::Id(id)) => Slot::new(tag::STRING_ID, int(Ptr(id))),
            VmScalar::String(StringRef::Temp(string)) => {
                let mut temps = self.temp_strings.borrow_mut();
                temps.push(string);
                Slot::new(tag::STRING_TEMP, (temps.len() - 1) as u64)
            }
            VmScalar::Function(VmFunctionRef::Ptr(ptr)) => Slot::new(tag::FUNC_INDEX, int(ptr)),
            VmScalar::Function(VmFunctionRef::Extern(function)) => {
                let mut functions = self.extern_functions.borrow_mut();
                functions.push(function);
                Slot::new(tag::FUNC_EXTERN, (functions.len() - 1) as u64)
            }
            VmScalar::Global(ptr) => Slot::new(tag::GLOBAL_PTR, int(ptr)),
            VmScalar::Field(ptr) => Slot::new(tag::FIELD, int(ptr)),
            VmScalar::EntityField(ent, field) => Slot {
                tag: tag::ENTITY_FIELD,
                aux: field.0 as u32,
                bits: entity(ent),
            },
            VmScalar::Bits(bits) => Slot::new(tag::BITS, bits.into()),
        })
    }

    /// Converts a value from its JIT representation.
    pub(crate) fn to_scalar(&self, slot: Slot) -> anyhow::Result<VmScalar> {
        let invalid = || anyhow::format_err!("Invalid JIT value {slot:?}. This is a bug!");
        let int = || Ptr(slot.bits as u32 as i32);
        let index = || usize::try_from(slot.bits).map_err(|_| invalid());

        Ok(match slot.tag {
            tag::VOID => VmScalar::Void,
            tag::FLOAT => VmScalar::Float(f32::from_bits(slot.bits as u32)),
            tag::ENTITY => VmScalar::Entity(std::num::NonZeroU64::new(slot.bits)),
            tag::STRING_ID => VmScalar::String(StringRef::Id(int().0)),
            tag::STRING_TEMP => VmScalar::String(StringRef::Temp(
                self.temp_strings
                    .borrow()
                    .get(index()?)
                    .ok_or_else(invalid)?
                    .clone(),
            )),
            tag::FUNC_INDEX => VmScalar::Function(VmFunctionRef::Ptr(int())),
            tag::FUNC_EXTERN => VmScalar::Function(VmFunctionRef::Extern(
                self.extern_functions
                    .borrow()
                    .get(index()?)
                    .ok_or_else(invalid)?
                    .clone(),
            )),
            tag::GLOBAL_PTR => VmScalar::Global(int()),
            tag::FIELD => VmScalar::Field(int()),
            tag::ENTITY_FIELD => {
                VmScalar::EntityField(std::num::NonZeroU64::new(slot.bits), Ptr(slot.aux as i32))
            }
            tag::BITS => VmScalar::Bits(u32::try_from(slot.bits).map_err(|_| invalid())?),
            _ => return Err(invalid()),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use super::*;
    use crate::userdata::{FnCall, QcType};

    #[derive(Debug, PartialEq)]
    struct Extern;

    impl QcType for Extern {
        fn type_(&self) -> crate::Type {
            crate::Type::Function
        }

        fn is_null(&self) -> bool {
            false
        }
    }

    impl ErasedFunction for Extern {
        fn dyn_signature(
            &self,
        ) -> anyhow::Result<arrayvec::ArrayVec<crate::Type, { crate::MAX_ARGS }>> {
            Ok(Default::default())
        }

        fn dyn_call(&self, _: FnCall<'_>) -> anyhow::Result<crate::Value> {
            Ok(crate::Value::Void)
        }
    }

    /// Every kind of value survives a round trip through a [`Slot`].
    #[test]
    fn slot_round_trip() {
        let inner = Inner {
            globals: Box::default(),
            temp_strings: RefCell::default(),
            extern_functions: RefCell::default(),
        };
        let entity = NonZeroU64::new(u64::MAX - 1);
        let values = [
            VmScalar::Void,
            VmScalar::Float(1.5),
            VmScalar::Float(-0.),
            VmScalar::Float(f32::NAN),
            VmScalar::Entity(None),
            VmScalar::Entity(entity),
            VmScalar::String(StringRef::Id(0)),
            VmScalar::String(StringRef::Id(-7)),
            VmScalar::String(StringRef::Temp(QcString::from_cstr(c"temp"))),
            VmScalar::Function(VmFunctionRef::Ptr(Ptr(3))),
            VmScalar::Function(VmFunctionRef::Extern(Arc::new(Extern))),
            VmScalar::Global(Ptr(12)),
            VmScalar::Field(Ptr(-1)),
            VmScalar::EntityField(entity, Ptr(40)),
            VmScalar::EntityField(None, Ptr(0)),
            VmScalar::Bits(0xdead_beef),
        ];

        for value in values {
            let slot = inner.to_slot(value.clone()).unwrap();
            let back = inner.to_scalar(slot).unwrap();
            // `NaN != NaN`, so compare floats by their bits.
            match (&value, &back) {
                (VmScalar::Float(a), VmScalar::Float(b)) => assert_eq!(a.to_bits(), b.to_bits()),
                // `VmFunctionRef`'s `PartialEq` never finds extern functions equal.
                (
                    VmScalar::Function(VmFunctionRef::Extern(a)),
                    VmScalar::Function(VmFunctionRef::Extern(b)),
                ) => assert!(Arc::ptr_eq(a, b)),
                _ => assert_eq!(value, back),
            }
        }

        assert!(inner.to_scalar(Slot::new(99, 0)).is_err());
        assert!(inner.to_scalar(Slot::new(tag::STRING_TEMP, 99)).is_err());
    }
}
