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
    /// The number of calls into QuakeC in progress (they can nest, see [`Inner::enter`]).
    active_runs: Cell<usize>,
    /// How large the tables may grow before they are garbage collected.
    gc_threshold: Cell<usize>,
}

/// The minimum size of the tables before they are garbage collected.
const MIN_GC_THRESHOLD: usize = 1024;

/// A call into QuakeC in progress, see [`Inner::enter`].
pub(crate) struct Run<'a>(&'a Inner);

impl Drop for Run<'_> {
    fn drop(&mut self) {
        let active = self.0.active_runs.get() - 1;
        self.0.active_runs.set(active);
        if active == 0 {
            self.0.maybe_collect_garbage();
        }
    }
}

impl JitState {
    /// Creates the state with the current values of `progs`' globals.
    pub(crate) fn new(progs: &Progs) -> anyhow::Result<Self> {
        let inner = Inner::default();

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

impl Default for Inner {
    fn default() -> Self {
        Self {
            globals: Box::default(),
            temp_strings: RefCell::default(),
            extern_functions: RefCell::default(),
            active_runs: Cell::new(0),
            gc_threshold: Cell::new(MIN_GC_THRESHOLD),
        }
    }
}

impl Inner {
    /// Starts a call into QuakeC. Until it ends (and no other calls are in progress), slots may
    /// be held outside of the globals, so the tables can't be garbage collected.
    pub(crate) fn enter(&self) -> Run<'_> {
        self.active_runs.set(self.active_runs.get() + 1);
        Run(self)
    }

    /// Removes the temporary strings and extern functions that no global refers to, if the
    /// tables have grown enough since the last time. This must only be called when no call into
    /// QuakeC is in progress, when the globals are the only slots.
    fn maybe_collect_garbage(&self) {
        let size = self.temp_strings.borrow().len() + self.extern_functions.borrow().len();
        if size < self.gc_threshold.get() {
            return;
        }

        let mut temps = self.temp_strings.borrow_mut();
        let mut functions = self.extern_functions.borrow_mut();
        let mut live_temps = Vec::new();
        let mut live_functions = Vec::new();
        let mut moved = hashbrown::HashMap::<(u32, u64), u64>::new();

        for cell in &self.globals {
            let mut slot = cell.get();
            let live = match slot.tag {
                tag::STRING_TEMP => &mut live_temps,
                tag::FUNC_EXTERN => &mut live_functions,
                _ => continue,
            };
            slot.bits = *moved.entry((slot.tag, slot.bits)).or_insert_with(|| {
                live.push(slot.bits as usize);
                (live.len() - 1) as u64
            });
            cell.set(slot);
        }

        *temps = live_temps.into_iter().map(|i| temps[i].clone()).collect();
        *functions = live_functions
            .into_iter()
            .map(|i| functions[i].clone())
            .collect();

        let size = temps.len() + functions.len();
        self.gc_threshold.set((2 * size).max(MIN_GC_THRESHOLD));
    }

    /// The global slots, for generated code to access by offset.
    pub(crate) fn globals(&self) -> &[Cell<Slot>] {
        &self.globals
    }

    pub(crate) fn global(&self, index: usize) -> anyhow::Result<VmScalar> {
        self.to_scalar(self.global_cell(index)?.get())
    }

    pub(crate) fn set_global(&self, index: usize, value: VmScalar) -> anyhow::Result<()> {
        let _run = self.enter();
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

    /// Temporary strings and extern functions that no global refers to are freed once no call into
    /// QuakeC is in progress, and the ones that are referred to keep their values.
    #[test]
    fn garbage_collection() {
        let inner = Inner {
            globals: vec![Cell::new(Slot::VOID); 3].into(),
            ..Inner::default()
        };
        let temp = |s: &str| VmScalar::String(StringRef::Temp(QcString::from_str(s)));
        let function: Arc<dyn ErasedFunction> = Arc::new(Extern);

        inner.set_global(2, temp("kept")).unwrap();
        inner
            .set_global(
                1,
                VmScalar::Function(VmFunctionRef::Extern(function.clone())),
            )
            .unwrap();

        // Slots may be held outside of the globals while a call is in progress.
        let run = inner.enter();
        for i in 0..2 * MIN_GC_THRESHOLD {
            inner.set_global(0, temp(&i.to_string())).unwrap();
        }
        assert!(inner.temp_strings.borrow().len() > 2 * MIN_GC_THRESHOLD);
        drop(run);

        assert_eq!(inner.temp_strings.borrow().len(), 2);
        assert_eq!(inner.extern_functions.borrow().len(), 1);
        assert_eq!(
            inner.global(0).unwrap(),
            temp(&(2 * MIN_GC_THRESHOLD - 1).to_string())
        );
        assert_eq!(inner.global(2).unwrap(), temp("kept"));
        assert_eq!(
            inner.global(1).unwrap(),
            VmScalar::Function(VmFunctionRef::Extern(function))
        );

        // Setting globals outside of a call collects garbage too.
        for i in 0..2 * MIN_GC_THRESHOLD {
            inner.set_global(0, temp(&i.to_string())).unwrap();
        }
        assert!(inner.temp_strings.borrow().len() <= MIN_GC_THRESHOLD);
    }

    /// Every kind of value survives a round trip through a [`Slot`].
    #[test]
    fn slot_round_trip() {
        let inner = Inner::default();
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
                _ => assert_eq!(value, back),
            }
        }

        assert!(inner.to_scalar(Slot::new(99, 0)).is_err());
        assert!(inner.to_scalar(Slot::new(tag::STRING_TEMP, 99)).is_err());
    }
}
