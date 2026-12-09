use std::cell::RefCell;

use parking_lot::{ReentrantMutex, ReentrantMutexGuard};

use crate::{
    Type,
    progs::{GlobalDef, VmScalar, VmScalarType, VmType},
};

/// The values of the globals stored in the VM, see [`GlobalRegistry::lock`].
#[derive(Debug)]
pub struct GlobalValues(RefCell<Box<[VmScalar]>>);

impl GlobalValues {
    #[inline]
    pub fn get_value(&self, index: usize) -> anyhow::Result<VmScalar> {
        self.0
            .borrow()
            .get(index)
            .cloned()
            .ok_or_else(|| anyhow::format_err!("Global {index} is out of range"))
    }

    #[inline]
    pub fn set_value(&self, index: usize, value: VmScalar) -> anyhow::Result<()> {
        *self
            .0
            .borrow_mut()
            .get_mut(index)
            .ok_or_else(|| anyhow::format_err!("Global {index} is out of range"))? = value;

        Ok(())
    }
}

/// QuakeC global memory that isn't provided by the host.
///
/// This covers every address in the `progs.dat` globals lump, not just the ones with definitions:
/// `qcc` allocates temporaries as globals without definitions, and optimizing compilers (e.g.
/// fteqcc) strip the definitions of immediates. Slots without a typed definition hold their raw
/// word (see [`VmScalar::Bits`]), which is typed lazily by whatever reads it. Locals are stored per
/// call frame instead, see `FunctionExecutionCtx`.
///
/// The values are behind a re-entrant lock rather than requiring `&mut` access, since QuakeC can be
/// re-entered from a builtin (e.g. a touch function run by `walkmove`). Running QuakeC locks it once
/// for the whole call, so that individual accesses only need a (non-atomic) `RefCell` borrow.
#[derive(Debug)]
pub struct GlobalRegistry {
    defs: Box<[GlobalDef]>,
    /// The values from the `progs.dat`, used to reset the globals and to initialize locals.
    initial: Box<[VmScalar]>,
    values: ReentrantMutex<GlobalValues>,
    /// For each address in the globals lump, whether the host may provide the global there (see
    /// [`GlobalRegistry::is_host`]).
    host: Box<[bool]>,
    /// For host addresses whose type the defs declare, that type (see
    /// [`GlobalRegistry::host_type`]).
    host_types: Box<[Option<Type>]>,
}

impl GlobalRegistry {
    /// Builds the global memory from the definitions and the raw globals lump.
    pub fn new<I>(defs: I, raw: &[u8]) -> anyhow::Result<Self>
    where
        I: IntoIterator<Item = GlobalDef>,
    {
        let mut defs = defs.into_iter().collect::<Vec<_>>();
        defs.sort_by_key(|def| def.offset);

        let (chunks, rest) = raw.as_chunks::<4>();
        if !rest.is_empty() {
            anyhow::bail!("Globals lump size ({}) is not a multiple of 4", raw.len());
        }

        let mut initial = chunks
            .iter()
            .map(|chunk| VmScalar::from_bits(*chunk))
            .collect::<Vec<_>>();

        for def in &defs {
            let types: &[VmScalarType] = match def.type_ {
                // Already initialized as untyped. Skipping these also means they don't overwrite a
                // typed def at the same offset (e.g. fteqcc's struct defs share an offset with
                // their first member).
                VmType::Scalar(VmScalarType::Void) => continue,
                VmType::Scalar(ty) => &[ty][..],
                VmType::Vector => &[VmScalarType::Float; 3][..],
            };

            for (i, ty) in types.iter().enumerate() {
                let offset = def.offset as usize + i;
                let bytes = chunks.get(offset).ok_or_else(|| {
                    anyhow::format_err!("Global {def} is outside of the globals lump")
                })?;

                initial[offset] = VmScalar::try_from_bytes(*ty, *bytes)
                    .map_err(|e| e.context(format!("Invalid initial value for global {def}")))?;
            }
        }

        Ok(Self {
            defs: defs.into(),
            values: ReentrantMutex::new(GlobalValues(RefCell::new(initial.clone().into()))),
            host: vec![false; initial.len()].into(),
            host_types: vec![None; initial.len()].into(),
            initial: initial.into(),
        })
    }

    /// The global definitions, sorted by offset.
    pub fn defs(&self) -> &[GlobalDef] {
        &self.defs
    }

    /// Whether the host may provide the global at `index`, in which case accesses to it go to the
    /// host first.
    #[inline]
    pub fn is_host(&self, index: usize) -> bool {
        self.host.get(index).copied().unwrap_or(false)
    }

    /// For each address in the globals lump, whether the host may provide the global there (see
    /// [`GlobalRegistry::is_host`]).
    #[allow(dead_code, reason = "only used by the JIT backend")]
    pub(crate) fn host_mask(&self) -> &[bool] {
        &self.host
    }

    /// The number of globals, i.e. the size of the globals lump in words.
    #[inline]
    pub fn len(&self) -> usize {
        self.initial.len()
    }

    /// Marks addresses that the host may provide (see [`GlobalRegistry::is_host`]).
    pub fn add_host(&mut self, offsets: impl IntoIterator<Item = usize>) {
        for offset in offsets {
            if let Some(host) = self.host.get_mut(offset) {
                *host = true;
            }
        }
    }

    /// Marks an address that the host provides with a known type, see [`GlobalRegistry::add_host`].
    pub fn add_host_typed(&mut self, offset: usize, ty: Type) {
        if let Some(host_ty) = self.host_types.get_mut(offset) {
            *host_ty = Some(ty);
        }
        self.add_host([offset]);
    }

    /// The type that the defs declare for the host global at `index`, if any. Host globals added
    /// without a type (with [`GlobalRegistry::add_host`]) have no known type.
    #[allow(dead_code, reason = "only used by the JIT backend")]
    pub fn host_type(&self, index: usize) -> Option<Type> {
        self.host_types.get(index).copied().flatten()
    }

    /// The value of a global as specified in the `progs.dat`.
    pub fn initial(&self, index: usize) -> anyhow::Result<&VmScalar> {
        self.initial
            .get(index)
            .ok_or_else(|| anyhow::format_err!("Global {index} is out of range"))
    }

    /// The initial values of a range of globals, used to initialize locals.
    ///
    /// This will return the range clamped to the initial size if there aren't enough
    /// globals, instead of returning an error.
    pub fn maximal_initial_range(&self, range: std::ops::Range<usize>) -> &[VmScalar] {
        let initial_max_idx = self.initial.len().saturating_sub(1);
        let clamped_range =
            range.start.clamp(0, initial_max_idx)..range.end.clamp(0, initial_max_idx);
        &self.initial[clamped_range]
    }

    /// Locks the values for the current thread, for the duration of a call into QuakeC. This is
    /// re-entrant, so builtins can call back into QuakeC.
    pub fn lock(&self) -> ReentrantMutexGuard<'_, GlobalValues> {
        self.values.lock()
    }

    pub fn get_value(&self, index: usize) -> anyhow::Result<VmScalar> {
        self.lock().get_value(index)
    }

    pub fn set_value(&self, index: usize, value: VmScalar) -> anyhow::Result<()> {
        self.lock().set_value(index, value)
    }

    /// Resets every global to its value in the `progs.dat`.
    pub fn reset(&self) {
        self.lock().0.borrow_mut().clone_from_slice(&self.initial);
    }
}
