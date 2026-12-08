//! Works out at compile time where each operand of a statement is stored.
//!
//! The interpreter looks up every operand at runtime (see `ExecutionCtx::get_scalar` and
//! `ExecutionCtx::set`), in this order:
//!
//! 1. If the address may be provided by the host, the host is asked first. If it doesn't provide
//!    the global, the lookup continues in memory.
//! 2. Reads of the return slots get the frame's last return value.
//! 3. Addresses in the frame are the frame's locals.
//! 4. Everything else is global memory.
//!
//! As none of this depends on runtime values, the JIT resolves it once per operand. This must
//! match the interpreter exactly, including for malformed `progs.dat`s (e.g. with frames that
//! overlap the return or parameter slots), which the tests check against `ExecutionMemory`.

use std::ops::Range;

use crate::{RETURN_ADDRS, progs::globals::GlobalRegistry};

/// What [`resolve`] needs to know about the globals: how many there are, and which the host may
/// provide.
pub(crate) trait GlobalLayout {
    /// The number of globals, see `GlobalRegistry::len`.
    fn len(&self) -> usize;
    /// Whether the host may provide the global at `index`, see `GlobalRegistry::is_host`.
    fn is_host(&self, index: usize) -> bool;
}

impl GlobalLayout for GlobalRegistry {
    fn len(&self) -> usize {
        GlobalRegistry::len(self)
    }

    fn is_host(&self, index: usize) -> bool {
        GlobalRegistry::is_host(self, index)
    }
}

/// Whether an operand is read or written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Access {
    Read,
    Write,
}

/// Where an address is in the VM's own memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mem {
    /// The given component of the frame's last return value. Only for reads: writes to the return
    /// slots go to the frame or to global memory.
    Return(usize),
    /// The local at this offset from the start of the frame.
    Local(usize),
    /// The global at this address.
    Global(usize),
    /// Past the end of the globals: accessing it fails with "Global N is out of range".
    OutOfRange(usize),
}

/// Where an operand is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Loc {
    /// A negative address: accessing it fails, as it can't be converted to an index.
    Negative,
    /// A global that the host may provide. If the host doesn't provide it, it is at `fallback`.
    Host { addr: usize, fallback: Mem },
    /// The VM's own memory.
    Mem(Mem),
}

/// Where the operand `addr` is, in a function whose frame is `frame` (see
/// `QcFunctionRef::frame_range`).
pub(crate) fn resolve(
    addr: i16,
    access: Access,
    frame: &Range<usize>,
    globals: &impl GlobalLayout,
) -> Loc {
    match usize::try_from(addr) {
        Ok(addr) => resolve_index(addr, access, frame, globals),
        Err(_) => Loc::Negative,
    }
}

/// Where the address `addr` is, see [`resolve`].
pub(crate) fn resolve_index(
    addr: usize,
    access: Access,
    frame: &Range<usize>,
    globals: &impl GlobalLayout,
) -> Loc {
    let mem = resolve_mem(addr, access, frame, globals.len());
    if globals.is_host(addr) {
        Loc::Host {
            addr,
            fallback: mem,
        }
    } else {
        Loc::Mem(mem)
    }
}

/// Where `addr` is in the VM's own memory, see `ExecutionMemory`.
fn resolve_mem(addr: usize, access: Access, frame: &Range<usize>, num_globals: usize) -> Mem {
    if access == Access::Read && RETURN_ADDRS.contains(&addr) {
        Mem::Return(addr - RETURN_ADDRS.start)
    } else if frame.contains(&addr) {
        Mem::Local(addr - frame.start)
    } else if addr < num_globals {
        Mem::Global(addr)
    } else {
        Mem::OutOfRange(addr)
    }
}

#[cfg(test)]
mod tests {
    use arrayvec::ArrayVec;
    use bump_scope::Bump;

    use super::*;
    use crate::{
        ExecutionMemory, QcMemory as _, QcMemoryMut as _, QcString,
        progs::{
            VmScalar,
            functions::{FunctionBody, FunctionDef, QcFunctionBody, Statement},
        },
    };

    const NUM_GLOBALS: usize = 20;

    fn registry() -> GlobalRegistry {
        let raw = (0..NUM_GLOBALS as u32)
            .flat_map(|i| (100 + i).to_le_bytes())
            .collect::<Vec<_>>();
        let mut registry = GlobalRegistry::new([], &raw).unwrap();
        registry.add_host([5, 12]);
        registry
    }

    /// Runs `check` with interpreter memory for a function whose frame is `frame`. Globals hold
    /// `100 + addr`, locals `200 + addr` and return slots `300 + i`.
    fn with_memory(frame: Range<usize>, check: impl FnOnce(&GlobalRegistry, ExecutionMemory<'_>)) {
        let registry = registry();
        let def = FunctionDef {
            index: 1,
            offset: 0,
            name: QcString::from_cstr(c"test"),
            source: QcString::from_cstr(c"test.qc"),
            args: ArrayVec::new(),
            body: FunctionBody::Progs(QcFunctionBody {
                locals: frame.clone(),
                statements: Vec::<Statement>::new().into(),
            }),
        };
        let function = def.as_qc().unwrap();
        let globals = registry.lock();

        let mut bump: Bump = Bump::new();
        bump.scoped(|alloc| {
            let locals = frame.clone().map(|addr| VmScalar::Bits(200 + addr as u32));
            let memory = ExecutionMemory {
                local: function.ctx(&alloc, locals.collect::<Vec<_>>()),
                global: &globals,
                last_ret: Some([301, 302, 303].map(VmScalar::Bits)),
            };
            check(&registry, memory);
        });
    }

    /// The frames to check: none, ordinary, and overlapping the return and parameter slots.
    const FRAMES: [Range<usize>; 4] = [0..0, 14..18, 2..9, 17..23];

    /// Reads resolve to the same value that the interpreter reads.
    #[test]
    fn reads_match_interpreter() {
        for frame in FRAMES {
            with_memory(frame.clone(), |registry, memory| {
                for addr in -2i16..(NUM_GLOBALS + 5) as i16 {
                    let loc = resolve(addr, Access::Read, &frame, registry);
                    let mem = match loc {
                        Loc::Negative => {
                            assert!(addr < 0);
                            continue;
                        }
                        Loc::Host {
                            addr: host,
                            fallback,
                        } => {
                            assert!(registry.is_host(host));
                            fallback
                        }
                        Loc::Mem(mem) => mem,
                    };

                    let actual = memory.get(addr as usize);
                    let expected = match mem {
                        Mem::Return(i) => VmScalar::Bits(301 + i as u32),
                        Mem::Local(i) => VmScalar::Bits(200 + (frame.start + i) as u32),
                        Mem::Global(i) => VmScalar::Bits(100 + i as u32),
                        Mem::OutOfRange(_) => {
                            assert!(actual.is_err(), "{addr} in {frame:?}: {actual:?}");
                            continue;
                        }
                    };
                    assert_eq!(actual.unwrap(), expected, "{addr} in {frame:?}: {loc:?}");
                }
            });
        }
    }

    /// Writes resolve to where the interpreter writes.
    #[test]
    fn writes_match_interpreter() {
        const WRITTEN: VmScalar = VmScalar::Bits(999);

        for frame in FRAMES {
            for addr in -2i16..(NUM_GLOBALS + 5) as i16 {
                with_memory(frame.clone(), |registry, mut memory| {
                    let loc = resolve(addr, Access::Write, &frame, registry);
                    let mem = match loc {
                        Loc::Negative => return assert!(addr < 0),
                        Loc::Host { fallback, .. } => fallback,
                        Loc::Mem(mem) => mem,
                    };

                    let result = memory.set(addr as usize, WRITTEN);
                    match mem {
                        Mem::Return(_) => panic!("Writes never go to the return value"),
                        Mem::Local(i) => {
                            assert_eq!(memory.local.get(frame.start + i).unwrap(), Some(WRITTEN));
                        }
                        Mem::Global(i) => assert_eq!(memory.global.get_value(i).unwrap(), WRITTEN),
                        Mem::OutOfRange(_) => assert!(result.is_err()),
                    }
                });
            }
        }
    }
}
